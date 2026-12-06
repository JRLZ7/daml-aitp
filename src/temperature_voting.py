"""Fitting-OOF confidence calibration and its fixed context combination (D-E039)."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from .common import load_config, repo_path, sha256, write_json
from .context_voting import VIEWS, verified_center
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .finetune import reserve_run, result_row, snapshot_sources
from .probability_calibration import calibrated_views, fit_calibration
from .regularization import paired_comparison
from .train import append_result


def validate_folds(path, fitting_ids, validation_ids):
    folds = json.loads(path.read_text())
    expected, excluded = set(fitting_ids), set(validation_ids)
    heldout = []
    if len(folds) != 3:
        raise ValueError('Expected the original three fitting folds')
    for fold in folds:
        training, current = set(fold['fitting_ids']), set(fold['heldout_ids'])
        if (training & current or training | current != expected or
                (training | current) & excluded or len(current) != len(fold['heldout_ids']) or
                len(training) != len(fold['fitting_ids'])):
            raise ValueError('Calibration fitting-fold leakage/coverage differs')
        heldout.extend(fold['heldout_ids'])
    if Counter(heldout) != Counter(fitting_ids):
        raise ValueError('Calibration heldout rows must appear exactly once')


def save_variants(config, output, provenance, base, parameters, cached_views, fresh_views,
                  records, classes, metadata, view_names, inputs):
    inputs.update({str(repo_path(member['checkpoint'])): member['checkpoint_sha256'] for member in base['members']})
    targets = np.asarray([classes.index(label) for label in records.label])
    reference = pd.read_csv(repo_path(config['reference_predictions']), dtype={'id': str})
    results = {}
    for name, weights in parameters['variants'].items():
        folder = output/name
        folder.mkdir()
        manifest = {'format_version': 1, 'architecture': 'category_calibrated_ensemble',
                    'classes': classes, 'split_metadata': metadata, 'base_manifest': config['base_manifest'],
                    'base_manifest_sha256': sha256(repo_path(config['base_manifest'])), 'views': view_names,
                    'temperatures': parameters['temperatures'], 'calibrated_weights': weights,
                    'rule': 'Temperature per member, category normalization within view, equal mean over views',
                    'learning_scope': 'fitting-only OOF; no main-validation fitting', 'config': config, 'provenance': provenance}
        write_json(folder/'manifest.json', manifest)
        expected = calibrated_views(cached_views, parameters['temperatures'], np.asarray(weights))
        restored = json.loads((folder/'manifest.json').read_text())
        actual = calibrated_views(fresh_views, restored['temperatures'], np.asarray(restored['calibrated_weights']))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
        if not np.array_equal(actual.argmax(1), expected.argmax(1)):
            raise ValueError('Calibrated fresh/reloaded labels differ')
        metrics = save_validation(folder, records.id.tolist(), targets, expected, classes)
        fresh_folder = folder/'full-image-recheck'
        fresh_folder.mkdir()
        save_validation(fresh_folder, records.id.tolist(), targets, actual, classes)
        current = pd.read_csv(folder/'val_predictions.csv', dtype={'id': str})
        verification = {'all_validation_labels_match': True, 'all_ids_targets_classes_match': True,
                        'manifest_sha256': sha256(folder/'manifest.json'),
                        'max_probability_difference': float(np.abs(actual-expected).max()),
                        'source_input_sha256': inputs,
                        'scope': 'Reloaded calibration on hashed actual image outputs from identical frozen members'}
        write_json(fresh_folder/'verification.json', verification)
        metrics.update(paired_vs_reference=paired_comparison(reference, current), **verification)
        write_json(folder/'metrics.json', metrics)
        results[name] = metrics
    if any(sha256(Path(path)) != digest for path, digest in inputs.items()):
        raise ValueError('Calibration source inputs changed during execution')
    target = int(np.ceil(.92*len(records)))
    summary = {'variants': results, 'target_correct': target, 'all_variants_verified': True,
               'any_variant_reaches_target': any(item['correct'] >= target for item in results.values())}
    write_json(output/'metrics.json', summary)
    return summary


def train(config, output, provenance):
    torch.set_num_threads(config['cpu_threads'])
    write_json(output/'config.json', config)
    write_json(output/'environment.json', {'python': sys.version, 'device': 'cpu', 'cpu_threads': torch.get_num_threads(),
               'packages': {name: version(name) for name in ['numpy', 'scipy', 'pandas', 'torch', 'scikit-learn']}})
    fit, validation, classes, metadata = load_training_records(repo_path(config['data_directory']), repo_path(config['split_directory']))
    base_path = repo_path(config['base_manifest'])
    base = json.loads(base_path.read_text())
    if base['classes'] != classes or base['split_metadata'] != metadata:
        raise ValueError('Calibration base metadata differs')
    folds_path = base_path.parent/'fitting_oof_folds.json'
    validate_folds(folds_path, fit.id.tolist(), validation.id.tolist())
    oof_paths = [base_path.parent/f'{member["name"]}_fitting_oof_predictions.csv' for member in base['members']]
    _, targets, oof = load_prediction_arrays(oof_paths, fit, classes)
    inputs = {str(path): sha256(path) for path in [base_path, folds_path, *oof_paths]}
    with threadpool_limits(limits=config['cpu_threads']):
        parameters = fit_calibration(oof, targets, np.asarray(base['weights']))
    # All learned parameters are persisted before main-validation probabilities are read.
    write_json(output/'calibration.json', parameters)
    inputs[str(output/'calibration.json')] = sha256(output/'calibration.json')
    checked_base, fresh, weights, proof_inputs = verified_center(config, validation, classes, metadata)
    if checked_base != base or not np.array_equal(weights, np.asarray(base['weights'])):
        raise ValueError('Calibration source changed after fitting')
    inputs.update(proof_inputs)
    validation_paths = [repo_path(member['predictions']) for member in base['members']]
    _, _, cached = load_prediction_arrays(validation_paths, validation, classes)
    inputs.update({str(path): sha256(path) for path in validation_paths})
    write_json(output/'input_sha256.json', inputs)
    return save_variants(config, output, provenance, base, parameters, [np.asarray(cached)], [fresh],
                          validation, classes, metadata, ['center'], inputs)


def combine_context(config, output, provenance):
    write_json(output/'config.json', config)
    _, records, classes, metadata = load_training_records(repo_path(config['data_directory']), repo_path(config['split_directory']))
    calibration_dir, context_dir = repo_path(config['calibration_directory']), repo_path(config['context_directory'])
    calibration_summary = json.loads((calibration_dir/'metrics.json').read_text())
    context_summary = json.loads((context_dir/'metrics.json').read_text())
    if not calibration_summary['all_variants_verified'] or not context_summary['all_views_from_verified_or_reloaded_images']:
        raise ValueError('Source calibration/context verification failed')
    base, center, _, inputs = verified_center(config, records, classes, metadata)
    context_manifest_path, context_proof_path = context_dir/'manifest.json', context_dir/'verification.json'
    context_manifest, context_proof = json.loads(context_manifest_path.read_text()), json.loads(context_proof_path.read_text())
    if (context_manifest['base_manifest_sha256'] != sha256(repo_path(config['base_manifest'])) or
            context_manifest['classes'] != classes or context_manifest['split_metadata'] != metadata or
            context_proof['manifest_sha256'] != sha256(context_manifest_path)):
        raise ValueError('Context/calibration bases differ')
    parameters = json.loads((calibration_dir/'calibration.json').read_text())
    for name, weights in parameters['variants'].items():
        path = calibration_dir/name/'manifest.json'
        proof = json.loads((calibration_dir/name/'full-image-recheck/verification.json').read_text())
        fitted = json.loads(path.read_text())
        if (not proof['all_validation_labels_match'] or proof['manifest_sha256'] != sha256(path) or
                fitted['base_manifest_sha256'] != sha256(repo_path(config['base_manifest'])) or
                fitted['classes'] != classes or fitted['split_metadata'] != metadata or
                fitted['temperatures'] != parameters['temperatures'] or fitted['calibrated_weights'] != weights):
            raise ValueError('Fitted calibration manifest changed')
        inputs[str(path)] = sha256(path)
        inputs[str(calibration_dir/name/'full-image-recheck/verification.json')] = sha256(calibration_dir/name/'full-image-recheck/verification.json')
    views = [center]
    for view in VIEWS[1:]:
        path = context_dir/f'{view}_member_probabilities.npz'
        if sha256(path) != context_proof['view_outputs_sha256'][view]:
            raise ValueError('Context view output hash differs')
        with np.load(path, allow_pickle=False) as stored:
            if (stored['ids'].tolist() != records.id.tolist() or stored['classes'].tolist() != classes or
                    stored['checkpoint_sha256'].tolist() != [member['checkpoint_sha256'] for member in base['members']]):
                raise ValueError('Context view member IDs/classes/checkpoints differ')
            views.append(stored['probabilities'].copy())
        inputs[str(path)] = sha256(path)
    for path in [context_manifest_path, context_proof_path, calibration_dir/'calibration.json',
                 calibration_dir/'metrics.json', context_dir/'metrics.json']:
        inputs[str(path)] = sha256(path)
    write_json(output/'input_sha256.json', inputs)
    return save_variants(config, output, provenance, base, parameters, views, views, records, classes, metadata, VIEWS, inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['train', 'combine-context'])
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--owner', required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    output, provenance = reserve_run(args.run_id)
    snapshot_sources(output)
    started, rows = time.perf_counter(), []
    decision = 'D-E039'
    try:
        summary = train(config, output, provenance) if args.command == 'train' else combine_context(config, output, provenance)
        for name, metrics in summary['variants'].items():
            row = result_row(args.run_id+'-'+name, args.owner, provenance, 'calibrated_category_'+name,
                             config['base_manifest'], decision)
            row.update(status='completed', val_accuracy=metrics['val_accuracy'], val_examples=metrics['val_examples'],
                       hypothesis='Fitting-only confidence calibration improves completed-model ensembles',
                       reference_run=config['reference_run'], notes_path=f'experiments/notes/{args.run_id}.md',
                       config_path=f'outputs/{args.run_id}/config.json', artifacts_path=f'outputs/{args.run_id}/{name}')
            rows.append(row)
        print(summary, flush=True)
    except Exception:
        (output/'failure.txt').write_text(traceback.format_exc())
        rows = [result_row(args.run_id, args.owner, provenance, 'calibrated_category', config['base_manifest'], decision)]
        raise
    finally:
        for row in rows:
            row['train_minutes'] = (time.perf_counter()-started)/60
            append_result(row)


if __name__ == '__main__':
    main()
