"""Fixed majority/probability voting with checkpoint-bound full-image verification."""

import argparse
import gc
import json
from pathlib import Path
import time
import traceback

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .classifier_screen import infer as infer_sklearn
from .common import ROOT, load_config, repo_path, sha256, write_json
from .context_views import context_transform
from .dataset import SceneDataset, load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import predict_probabilities, save_validation
from .finetune import reserve_run, result_row, snapshot_sources
from .models import load_checkpoint
from .regularization import paired_comparison
from .train import append_result


def vote(arrays):
    values = np.asarray(arrays, dtype=np.float64)
    if (values.ndim != 3 or values.shape[0] < 2 or not np.isfinite(values).all() or
            (values < 0).any() or (values > 1).any() or
            not np.allclose(values.sum(2), 1., atol=1e-5, rtol=0)):
        raise ValueError('Invalid voting distributions')
    soft = values.mean(0)
    decisions = values.argmax(2)
    counts = np.zeros(soft.shape, dtype=np.int64)
    for decisions_per_member in decisions:
        counts[np.arange(len(counts)), decisions_per_member] += 1
    tied = counts == counts.max(1, keepdims=True)
    # np.argmax resolves any remaining numerical tie by fixed class order.
    hard = np.where(tied, soft, -1.).argmax(1)
    return soft, hard, counts


def save_votes(output, ids, targets, arrays, classes):
    output.mkdir(parents=True, exist_ok=True)
    soft, hard, counts = vote(arrays)
    reference = pd.DataFrame({'id': ids, 'true_label': [classes[t] for t in targets],
                              'pred_label': [classes[t] for t in arrays[0].argmax(1)]})
    soft_dir, hard_dir = output / 'soft', output / 'hard'
    soft_dir.mkdir()
    hard_dir.mkdir()
    soft_metrics = save_validation(soft_dir, ids, targets, soft, classes)
    hard_frame = pd.DataFrame({'id': ids, 'true_label': [classes[t] for t in targets],
                               'pred_label': [classes[t] for t in hard],
                               'winning_votes': counts[np.arange(len(ids)), hard],
                               'vote_fraction': counts[np.arange(len(ids)), hard] / len(arrays)})
    for index, label in enumerate(classes):
        hard_frame['votes_' + label] = counts[:, index]
    hard_frame.to_csv(hard_dir / 'val_predictions.csv', index=False)
    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(confusion, (targets, hard), 1)
    pd.DataFrame(confusion, index=classes, columns=classes).to_csv(hard_dir / 'confusion_matrix.csv')
    hard_metrics = {'val_accuracy': float((hard == targets).mean()), 'correct': int((hard == targets).sum()),
                    'val_examples': len(ids), 'tie_examples': int(((counts == counts.max(1, keepdims=True)).sum(1) > 1).sum()),
                    'score_semantics': 'Majority counts; fractions are not calibrated probabilities'}
    results = {}
    for mode, metrics, frame in [('soft', soft_metrics, pd.read_csv(soft_dir / 'val_predictions.csv', dtype={'id': str})),
                                  ('hard', hard_metrics, hard_frame)]:
        metrics['paired_vs_first_member'] = paired_comparison(reference, frame)
        metrics['members_correct'] = [int((array.argmax(1) == targets).sum()) for array in arrays]
        write_json(output / mode / 'metrics.json', metrics)
        results[mode] = metrics
    write_json(output / 'comparison.json', results)
    return results


def combine(args):
    config = load_config(args.config)
    output, provenance = reserve_run(args.run_id)
    started = time.perf_counter()
    rows = []
    try:
        snapshot_sources(output)
        _, val, classes, metadata = load_training_records(repo_path(config['data_directory']),
                                                         repo_path(config['split_directory']))
        paths = [repo_path(member['predictions']) for member in config['members']]
        ids, targets, arrays = load_prediction_arrays(paths, val, classes)
        manifest = {'classes': classes, 'split_metadata': metadata, 'config': config,
                    'rules': {'weights': 'equal', 'hard_ties': 'mean_probability_among_tied_classes_then_class_order'},
                    'members': [{**member, 'checkpoint_sha256': sha256(repo_path(member['checkpoint'])),
                                 'predictions_sha256': sha256(repo_path(member['predictions']))}
                                for member in config['members']]}
        write_json(output / 'manifest.json', manifest)
        results = save_votes(output, ids, targets, arrays, classes)
        for mode, metrics in results.items():
            row = result_row(f'{args.run_id}-{mode}', args.owner, provenance, f'{mode}_voting',
                             ';'.join(member['name'] for member in config['members']), 'D-E027')
            row.update(status='completed', val_accuracy=metrics['val_accuracy'], val_examples=len(val),
                       notes_path=f'experiments/notes/{args.run_id}.md',
                       config_path=f'outputs/{args.run_id}/manifest.json', artifacts_path=f'outputs/{args.run_id}/{mode}',
                       reference_run='E026-finetuned-linear-svm-search-v1')
            rows.append(row)
        print(results, flush=True)
    except Exception:
        (output / 'failure.txt').write_text(traceback.format_exc())
        rows = [result_row(args.run_id, args.owner, provenance, 'voting', str(args.config), 'D-E027')]
        raise
    finally:
        for row in rows:
            row['train_minutes'] = (time.perf_counter() - started) / 60
            append_result(row)


@torch.inference_mode()
def infer_members(manifest, records, image_root, batch_size=8, crop_view=None):
    arrays = []
    for member in manifest['members']:
        path = repo_path(member['checkpoint'])
        if sha256(path) != member['checkpoint_sha256']:
            raise ValueError('Ensemble member checkpoint hash changed')
        print(f'Predicting member {member["name"]}', flush=True)
        if member['backend'] == 'sklearn':
            bundle = joblib.load(path)
            metadata = bundle
            if metadata['classes'] != manifest['classes'] or metadata['split_metadata'] != manifest['split_metadata']:
                raise ValueError('SVM member class order or split differs')
            ids, probabilities = infer_sklearn(bundle, records, image_root, torch.device('cpu'), batch_size, crop_view=crop_view)
            del bundle
        elif member['backend'] == 'neural':
            model, transform, metadata = load_checkpoint(path, torch.device('cpu'))
            transform = context_transform(transform, crop_view)
            if metadata['classes'] != manifest['classes'] or metadata['split_metadata'] != manifest['split_metadata']:
                raise ValueError('Neural member class order or split differs')
            dataset = SceneDataset(records, image_root, manifest['classes'], transform)
            ids, _, probabilities = predict_probabilities(model, DataLoader(dataset, batch_size=batch_size,
                                                                            shuffle=False, num_workers=0), torch.device('cpu'))
            del model
        else:
            raise ValueError('Unknown ensemble backend')
        if ids != records['id'].tolist():
            raise ValueError('Ensemble member prediction order differs')
        arrays.append(probabilities)
        del metadata
        gc.collect()
    return arrays


def verify_images(args):
    manifest = json.loads(args.manifest.read_text())
    config = manifest['config']
    _, records, classes, metadata = load_training_records(repo_path(config['data_directory']),
                                                         repo_path(config['split_directory']))
    if classes != manifest['classes'] or metadata != manifest['split_metadata']:
        raise ValueError('Ensemble manifest differs from shared split/classes')
    torch.set_num_threads(4)
    if args.output_dir.exists():
        raise ValueError('Verification output exists; do not overwrite')
    arrays = infer_members(manifest, records, repo_path(config['data_directory']) / 'images', args.batch_size)
    paths = [repo_path(member['predictions']) for member in manifest['members']]
    for member, path in zip(manifest['members'], paths):
        if sha256(path) != member['predictions_sha256']:
            raise ValueError('Cached ensemble prediction file changed')
    ids, targets, cached = load_prediction_arrays(paths, records, classes)
    differences = []
    for fresh, expected in zip(arrays, cached):
        np.testing.assert_allclose(fresh, expected, rtol=0, atol=1e-5)
        if not np.array_equal(fresh.argmax(1), expected.argmax(1)):
            raise ValueError('Full-image member labels differ')
        differences.append(float(np.abs(fresh - expected).max()))
    fresh_soft, fresh_hard, _ = vote(arrays)
    cached_soft, cached_hard, _ = vote(cached)
    if not np.array_equal(fresh_soft.argmax(1), cached_soft.argmax(1)) or not np.array_equal(fresh_hard, cached_hard):
        raise ValueError('Full-image ensemble labels differ')
    results = save_votes(args.output_dir, ids, targets, arrays, classes)
    write_json(args.output_dir / 'verification.json', {'all_member_labels_match': True,
               'both_voting_labels_match': True, 'member_max_probability_differences': differences,
               'manifest_sha256': sha256(args.manifest), 'validation_examples': len(records)})
    print(results, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    combining = commands.add_parser('combine')
    combining.add_argument('--config', type=Path, required=True)
    combining.add_argument('--run-id', required=True)
    combining.add_argument('--owner', required=True)
    verifying = commands.add_parser('verify-images')
    verifying.add_argument('--manifest', type=Path, required=True)
    verifying.add_argument('--output-dir', type=Path, required=True)
    verifying.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    if args.command == 'combine':
        combine(args)
    else:
        if args.batch_size < 1:
            parser.error('Batch size must be positive')
        verify_images(args)


if __name__ == '__main__':
    main()
