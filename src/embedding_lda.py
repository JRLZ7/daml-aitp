"""One fixed shrinkage LDA on completed frozen-model embeddings (D-E037)."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
import warnings

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from .classifier_screen import probabilities
from .common import load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .discriminant_stack import estimator
from .evaluate import save_validation
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import load_component, normalized_features
from .regularization import paired_comparison
from .train import append_result


def verified_fresh_features(bundle, records, cache_path, proof_path, origin_path):
    proof = json.loads(proof_path.read_text())
    if not proof['all_validation_labels_match'] or not proof['all_ids_targets_classes_match']:
        raise ValueError('Origin image verification did not pass')
    if (proof['fresh_feature_cache_sha256'] != sha256(cache_path) or
            proof['bundle_sha256'] != sha256(origin_path)):
        raise ValueError('Origin feature/bundle hash differs')
    cache = torch.load(cache_path, map_location='cpu', weights_only=True)
    classes = bundle['classes']
    expected_sources = [bundle['input_sha256'][str(repo_path(spec['checkpoint']))]
                        for spec in bundle['config']['components']]
    for key, expected in [('ids', records.id.tolist()),
                           ('targets', [classes.index(label) for label in records.label]),
                           ('classes', classes), ('split_metadata', bundle['split_metadata']),
                           ('component_dimensions', bundle['component_dimensions']),
                           ('source_checkpoint_sha256', expected_sources)]:
        if cache[key] != expected:
            raise ValueError(f'Fresh feature {key} differs')
    if (len(cache['blocks']) != len(expected_sources) or
            [block.shape[1] for block in cache['blocks']] != bundle['component_dimensions'] or
            any(len(block) != len(records) for block in cache['blocks'])):
        raise ValueError('Fresh feature storage dimensions differ')
    return normalized_features(cache['blocks']).double().numpy()


def run(config, output, provenance):
    torch.set_num_threads(config['cpu_threads'])
    features_config = load_config(repo_path(config['feature_config']))
    config = {**config, 'components': features_config['components'], 'data': features_config['data'],
              'seed': features_config['seed']}
    write_json(output/'config.json', config)
    write_json(output/'environment.json', {'python': sys.version, 'device': 'cpu',
               'cpu_threads': torch.get_num_threads(), 'estimator_randomness': 'deterministic',
               'packages': {name: version(name) for name in ['torch', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'joblib']}})
    (output/'environment.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    fit, val, classes, metadata = load_training_records(repo_path(config['data']['directory']),
                                                       repo_path(config['data']['split_directory']))
    encoders, fitting, validation, hashes = [], [], [], {}
    for spec in config['components']:
        checkpoint, blocks, sources = load_component(spec, fit, val, classes, metadata)
        encoders.append(checkpoint)
        fitting.append(blocks[0])
        validation.append(blocks[1])
        hashes.update(sources)
    hashes[str(repo_path(config['feature_config']))] = sha256(repo_path(config['feature_config']))
    write_json(output/'input_sha256.json', hashes)
    x_fit, x_val = normalized_features(fitting).double().numpy(), normalized_features(validation).double().numpy()
    y_fit = np.asarray([classes.index(label) for label in fit.label])
    y_val = np.asarray([classes.index(label) for label in val.label])
    classifier = estimator('lda')
    with warnings.catch_warnings(record=True) as captured, threadpool_limits(limits=config['cpu_threads']):
        warnings.simplefilter('always')
        classifier.fit(x_fit, y_fit)
        expected = probabilities(classifier, x_val, len(classes))
        bundle = {'classifier': classifier, 'classes': classes, 'split_metadata': metadata,
                  'normalization': 'per_image_per_component_l2', 'feature_dimensions': x_fit.shape[1],
                  'component_dimensions': [block.shape[1] for block in fitting], 'encoder_checkpoints': encoders,
                  'input_sha256': hashes, 'config': config, 'provenance': provenance}
        joblib.dump(bundle, output/'best_bundle.joblib', compress=0)
        restored = joblib.load(output/'best_bundle.joblib')
        reloaded = probabilities(restored['classifier'], x_val, len(classes))
        np.testing.assert_allclose(reloaded, expected, rtol=0, atol=1e-12)
        metrics = save_validation(output, val.id.tolist(), y_val, expected, classes)
        fresh_path, proof_path, origin_path = [repo_path(config[key]) for key in
                                               ['fresh_features', 'fresh_verification', 'origin_bundle']]
        fresh = verified_fresh_features(restored, val, fresh_path, proof_path, origin_path)
        actual = probabilities(restored['classifier'], fresh, len(classes))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
        if not np.array_equal(actual.argmax(1), expected.argmax(1)):
            raise ValueError('Fresh-image-output LDA labels differ')
    fresh_output = output/'full-image-recheck'
    fresh_output.mkdir()
    save_validation(fresh_output, val.id.tolist(), y_val, actual, classes)
    verification = {'all_validation_labels_match': True, 'all_ids_targets_classes_match': True,
                    'scope': 'Reloaded head on hashed actual fresh-image outputs of identical frozen encoders',
                    'bundle_sha256': sha256(output/'best_bundle.joblib'),
                    'origin_bundle_sha256': sha256(origin_path), 'origin_verification_sha256': sha256(proof_path),
                    'fresh_feature_cache_sha256': sha256(fresh_path),
                    'max_probability_difference': float(np.abs(actual-expected).max())}
    write_json(fresh_output/'verification.json', verification)
    reference = pd.read_csv(repo_path(config['reference_predictions']), dtype={'id': str})
    current = pd.read_csv(output/'val_predictions.csv', dtype={'id': str})
    metrics.update(warnings=[str(item.message) for item in captured], feature_dimensions=x_fit.shape[1],
                   paired_vs_reference=paired_comparison(reference, current), **verification)
    write_json(output/'metrics.json', metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--owner', required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    output, provenance = reserve_run(args.run_id)
    snapshot_sources(output)
    row = result_row(args.run_id, args.owner, provenance, 'embedding_shrinkage_lda',
                     config['feature_config'], config['decision_id'])
    row.update(reference_run=config['reference_run'], hypothesis='Shrinkage LDA exploits covariance of full completed-model embeddings')
    started = time.perf_counter()
    try:
        metrics = run(config, output, provenance)
        row.update(status='completed', val_accuracy=metrics['val_accuracy'], val_examples=metrics['val_examples'])
        print(metrics, flush=True)
    except Exception:
        (output/'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        row['train_minutes'] = (time.perf_counter()-started)/60
        append_result(row)


if __name__ == '__main__':
    main()
