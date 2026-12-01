"""Fixed probability ensembles with pinned members and manifest-aligned validation."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .common import (ROOT, choose_device, git_state, load_config, repo_path,
                     seed_everything, sha256, write_json)
from .dataset import SceneDataset, load_training_records
from .evaluate import predict_probabilities, save_validation
from .models import load_checkpoint
from .regularization import paired_comparison
from .train import append_result


def check_probabilities(probabilities, rows, classes):
    values = np.asarray(probabilities, dtype=np.float64)
    if (values.shape != (rows, classes) or not np.isfinite(values).all() or
            (values < 0).any() or (values > 1).any() or
            not np.allclose(values.sum(1), 1., rtol=0, atol=1e-5)):
        raise ValueError('Invalid probability shape, values, or row sums')
    return values


def align_probabilities(frame, records, classes):
    if (not frame['id'].is_unique or not records['id'].is_unique or
            set(frame['id']) != set(records['id'])):
        raise ValueError('Duplicate or mismatched prediction IDs')
    expected = ['p_' + label for label in classes]
    if set(c for c in frame if c.startswith('p_')) != set(expected):
        raise ValueError('Probability class columns differ from classes.csv')
    aligned = frame.set_index('id').loc[records['id']]
    if ('label' in records and ('true_label' not in aligned or
            aligned['true_label'].tolist() != records['label'].tolist())):
        raise ValueError('Prediction true labels differ from training manifest')
    probabilities = check_probabilities(aligned[expected].to_numpy(), len(records), len(classes))
    if 'pred_label' in aligned:
        predicted = [classes[i] for i in probabilities.argmax(1)]
        if predicted != aligned['pred_label'].tolist():
            raise ValueError('Saved labels disagree with probability argmax')
    return probabilities


def average_probabilities(arrays, weights):
    weights = np.asarray(weights, dtype=np.float64)
    if (len(arrays) != len(weights) or len(arrays) < 2 or
            not np.isfinite(weights).all() or (weights <= 0).any() or
            not np.isclose(weights.sum(), 1., rtol=0, atol=1e-12)):
        raise ValueError('Ensemble needs at least two positive weights summing to one')
    shape = np.asarray(arrays[0]).shape
    if len(shape) != 2:
        raise ValueError('Probability matrix must have two dimensions')
    checked = [check_probabilities(a, *shape) for a in arrays]
    return sum(weight * values for weight, values in zip(weights, checked))


def build_cached(config, output):
    data = repo_path(config['data']['directory'])
    _, val, classes, metadata = load_training_records(data, repo_path(config['data']['split_directory']))
    arrays, frames, members = [], [], []
    for member in config['members']:
        directory = repo_path(member['directory'])
        checkpoint = directory / 'best.pt'
        csv_path = directory / 'val_predictions.csv'
        if (sha256(checkpoint) != member['checkpoint_sha256'] or
                sha256(csv_path) != member['probabilities_sha256']):
            raise ValueError('Member checkpoint or probability checksum mismatch')
        if (json.loads((directory / 'class_order.json').read_text()) != classes or
                json.loads((directory / 'split_metadata.json').read_text()) != metadata):
            raise ValueError('Member class order or split metadata mismatch')
        frame = pd.read_csv(csv_path)
        frames.append(frame)
        arrays.append(align_probabilities(frame, val, classes))
        members.append({**member, 'checkpoint': str(checkpoint.relative_to(ROOT))})
    probabilities = average_probabilities(arrays, [m['weight'] for m in members])
    targets = val['label'].map({c: i for i, c in enumerate(classes)}).to_numpy()
    metrics = save_validation(output, val['id'].tolist(), targets, probabilities, classes)
    metrics['val_loss'] = float(-np.log(np.maximum(probabilities[np.arange(len(val)), targets], 1e-15)).mean())
    candidate = pd.read_csv(output / 'val_predictions.csv')
    metrics['paired_vs_members'] = {m['run_id']: paired_comparison(f, candidate)
                                    for m, f in zip(members, frames)}
    recipe = {'format_version': 1, 'architecture': 'probability_ensemble',
              'classes': classes, 'split_metadata': metadata, 'members': members,
              'seed': config['project']['seed'], 'data': config['data'],
              'combination': 'arithmetic_mean_of_softmax_probabilities',
              'config': config}
    write_json(output / 'ensemble.json', recipe)
    return metrics


def predict_records(recipe, records, data, device):
    if recipe['combination'] != 'arithmetic_mean_of_softmax_probabilities':
        raise ValueError('Unsupported ensemble combination')
    arrays = []
    for member in recipe['members']:
        checkpoint_path = repo_path(member['checkpoint'])
        if sha256(checkpoint_path) != member['checkpoint_sha256']:
            raise ValueError('Member checkpoint checksum mismatch')
        model, transform, checkpoint = load_checkpoint(checkpoint_path, device)
        if (checkpoint['classes'] != recipe['classes'] or
                checkpoint['split_metadata'] != recipe['split_metadata']):
            raise ValueError('Ensemble member class order or split metadata mismatch')
        dataset = SceneDataset(records, data / 'images', recipe['classes'], transform)
        loader = DataLoader(dataset, batch_size=member['batch_size'], shuffle=False, num_workers=0)
        ids, _, probabilities = predict_probabilities(model, loader, device)
        if ids != records['id'].tolist():
            raise ValueError('Full-image prediction IDs differ from manifest order')
        arrays.append(probabilities)
        del model, loader, dataset
        if device.type == 'mps':
            torch.mps.empty_cache()
        elif device.type == 'cuda':
            torch.cuda.empty_cache()
    return average_probabilities(arrays, [m['weight'] for m in recipe['members']])


def evaluate_cache(args):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_id):
        raise ValueError('Invalid run ID')
    note = ROOT / 'experiments/notes' / f'{args.run_id}.md'
    if not note.is_file():
        raise ValueError('Create a pre-run note before executing')
    if args.run_id in pd.read_csv(ROOT / 'experiments/results.csv')['run_id'].tolist():
        raise ValueError('Run ID already recorded')
    config = load_config(args.config)
    provenance = git_state()
    output = ROOT / 'outputs' / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'config.json', config)
    write_json(output / 'git.json', provenance)
    (output / 'environment.txt').write_text(subprocess.check_output(
        [sys.executable, '-m', 'pip', 'freeze'], text=True))
    row = dict(run_id=args.run_id, date=datetime.now(ZoneInfo('America/New_York')).date().isoformat(),
               owner=args.owner, decision_id=config['experiment']['decision_id'],
               hypothesis=config['experiment']['hypothesis'], reference_run=config['experiment']['reference_run'],
               status='failed', code_commit=provenance['commit'], dirty_worktree=provenance['dirty'],
               config_path=f'outputs/{args.run_id}/config.json', split_metadata_path='splits/metadata.json',
               seed=config['project']['seed'], architecture='probability_ensemble',
               pretrained_source=';'.join(m['run_id'] for m in config['members']),
               artifacts_path=f'outputs/{args.run_id}', notes_path=str(note.relative_to(ROOT)))
    started = time.perf_counter()
    try:
        metrics = build_cached(config, output)
        metrics['evaluation_minutes'] = (time.perf_counter() - started) / 60
        metrics['training_performed'] = False
        write_json(output / 'metrics.json', metrics)
        row.update(status='completed', val_accuracy=metrics['val_accuracy'],
                   val_examples=metrics['val_examples'], train_minutes=metrics['evaluation_minutes'])
    except Exception:
        (output / 'failure.txt').write_text(traceback.format_exc())
        append_result(row)
        raise
    append_result(row)
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    cached = commands.add_parser('evaluate-cache', help='Evaluate fixed weights on pinned saved validation probabilities')
    cached.add_argument('--config', type=Path, required=True)
    cached.add_argument('--run-id', required=True)
    cached.add_argument('--owner', required=True)
    for name in ('evaluate', 'predict'):
        command = commands.add_parser(name, help='Recreate probabilities from saved models and actual images')
        command.add_argument('--recipe', type=Path, required=True)
        command.add_argument('--data-dir', type=Path, default=repo_path('data/raw'))
        command.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
        if name == 'evaluate':
            command.add_argument('--split-dir', type=Path, default=repo_path('splits'))
            command.add_argument('--output-dir', type=Path, required=True)
        else:
            command.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'evaluate-cache':
        evaluate_cache(args)
        return
    recipe = json.loads(args.recipe.read_text())
    seed_everything(recipe['seed'])
    torch.set_num_threads(4)
    device = choose_device(args.device)
    classes = pd.read_csv(args.data_dir / 'classes.csv')['label'].tolist()
    if classes != recipe['classes']:
        raise ValueError('Ensemble class order differs from classes.csv')
    if args.command == 'evaluate':
        _, records, _, metadata = load_training_records(args.data_dir, args.split_dir)
        if metadata != recipe['split_metadata']:
            raise ValueError('Ensemble validation split mismatch')
        args.output_dir.mkdir(parents=True, exist_ok=False)
        probabilities = predict_records(recipe, records, args.data_dir, device)
        targets = records['label'].map({c: i for i, c in enumerate(classes)}).to_numpy()
        metrics = save_validation(args.output_dir, records['id'].tolist(), targets, probabilities, classes)
        write_json(args.output_dir / 'evaluation.json', {**metrics, 'device': str(device),
                   'recipe_sha256': sha256(args.recipe)})
        print(metrics)
    else:
        if args.output.exists():
            raise ValueError('Output already exists')
        records = pd.read_csv(args.data_dir / 'test.csv', dtype=str)[['id', 'file_path']]
        sample = pd.read_csv(args.data_dir / 'sample_submission.csv', dtype=str)
        if (list(sample.columns) != ['id', 'label'] or not sample.id.is_unique or
                not records.id.is_unique or set(sample.id) != set(records.id)):
            raise ValueError('Invalid test/sample IDs or columns')
        probabilities = predict_records(recipe, records, args.data_dir, device)
        labels = pd.Series([classes[i] for i in probabilities.argmax(1)], index=records.id)
        result = pd.DataFrame({'id': sample.id, 'label': sample.id.map(labels)})
        if result.isna().any().any():
            raise ValueError('Missing submission predictions')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False)
        print(f'Saved {len(result)} predictions; nothing uploaded to Kaggle.')


if __name__ == '__main__':
    main()
