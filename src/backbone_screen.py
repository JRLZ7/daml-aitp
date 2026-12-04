"""Profile and execute audited backbones with an explicit bounded or unlimited budget."""

import argparse
from datetime import datetime
import gc
import json
import math
from pathlib import Path
import time
import traceback
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .common import ROOT, git_state, sha256, write_json
from .dataset import SceneDataset, load_training_records
from .evaluate import predict_probabilities
from .finetune import reserve_run, result_row, snapshot_sources
from .models import load_checkpoint
from .timm_models import TimmSceneClassifier, input_policy
from .train import append_result, run


class BudgetExpired(RuntimeError):
    pass


class BudgetLoader(DataLoader):
    deadline = float('inf')

    def __iter__(self):
        for batch in super().__iter__():
            if time.time() >= self.deadline:
                raise BudgetExpired('CPU deadline reached; preserving partial artifacts without claiming completion')
            yield batch


def recipe(entry, threads, batch_size):
    shuffle = entry['backend'] == 'torchvision'
    return {'project': {'seed': 42},
            'data': {'directory': 'data', 'split_directory': 'splits', 'batch_size': batch_size, 'num_workers': 0},
            'model': {'architecture': 'shufflenet_v2_x1_0' if shuffle else entry['model_config']['architecture'],
                      'backend': 'torchvision_shufflenet' if shuffle else 'timm',
                      'pretrained_weights': entry['weights'] if shuffle else entry['identifier'],
                      'freeze_encoder': True,
                      'preprocessing': 'pretrained_weights_transforms' if shuffle else 'timm_published_eval'},
            'training': {'device': 'cpu', 'cpu_threads': threads, 'head_batch_size': 128, 'epochs': 30,
                         'learning_rate': .001, 'weight_decay': .0001, 'optimizer': 'AdamW',
                         'loss': 'cross_entropy', 'selection_metric': 'validation_accuracy'},
            'experiment': {'decision_id': 'D-E022', 'reference_run': 'E015-convnext-independent-v1-control'}}


def profile(entry, fit, classes, batch_size):
    if entry['backend'] == 'torchvision':
        from torchvision.models import ShuffleNet_V2_X1_0_Weights
        from .torchvision_backbones import ShuffleSceneClassifier
        model = ShuffleSceneClassifier(len(classes))
        transform = ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1.transforms()
    else:
        model = TimmSceneClassifier(entry['identifier'], entry['model_config'], len(classes))
        transform, _ = input_policy(model)
    model.eval().requires_grad_(False)
    dataset = SceneDataset(fit.iloc[:batch_size], ROOT / 'data/images', classes, transform)
    images, _, _ = next(iter(DataLoader(dataset, batch_size=batch_size)))
    with torch.inference_mode():
        model.encoder(images)  # Kernel initialization is excluded from the timed step.
        started = time.perf_counter()
        features = model.encoder(images)
        elapsed = time.perf_counter() - started
    if features.ndim != 2 or features.shape != (len(images), model.head.in_features):
        raise ValueError('Encoder does not return the documented pooled feature shape')
    del model, images, features
    gc.collect()
    return elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite-id', default='E022-architecture-screen-v1')
    parser.add_argument('--owner', required=True)
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument('--deadline', help='ISO timestamp with explicit timezone')
    budget.add_argument('--no-deadline', action='store_true', help='Explicitly allow completion without a time limit')
    parser.add_argument('--reuse-suite', type=Path, help='Prior status.json; reuse only verified completed identities')
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    deadline = float('inf')
    if args.deadline:
        ending = datetime.fromisoformat(args.deadline)
        if ending.tzinfo is None:
            parser.error('Deadline must contain a timezone')
        deadline = ending.timestamp()
    if min(args.cpu_threads, args.batch_size) < 1:
        parser.error('CPU threads and batch size must be positive')
    output = ROOT / 'outputs' / args.suite_id
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'status.json').exists():
        raise ValueError('Suite already started; use a new suite ID rather than overwrite status')
    entries = json.loads((ROOT / 'configs/backbone_sources.json').read_text(encoding='utf-8'))
    fit, val, classes, _ = load_training_records(ROOT / 'data', ROOT / 'splits')
    torch.set_num_threads(args.cpu_threads)
    snapshot_sources(output)
    write_json(output / 'schedule.json', {'deadline': args.deadline, 'cpu_threads': args.cpu_threads,
                                        'unlimited': args.no_deadline,
                                        'reuse_suite': None if args.reuse_suite is None else str(args.reuse_suite),
                                        'reuse_suite_sha256': None if args.reuse_suite is None else sha256(args.reuse_suite),
                                        'batch_size': args.batch_size, 'policy': 'requested order; profile-only gate; 30 fixed head epochs'})
    states = []
    previous = {} if args.reuse_suite is None else {
        item['identifier']: item for item in json.loads(args.reuse_suite.read_text())
        if item['status'] == 'completed'}
    for entry in entries:
        state = {key: entry.get(key) for key in ['slug', 'name', 'identifier', 'requested_identifier', 'authorized_substitution']}
        state['status'] = 'pending' if entry['status'] == 'approved' else entry['status']
        if entry.get('reason'):
            state['reason'] = entry['reason']
        states.append(state)

    def persist():
        write_json(output / 'status.json', states)
        pd.DataFrame(states).to_csv(output / 'comparison.csv', index=False)

    persist()
    for entry, state in zip(entries, states):
        if state['status'] != 'pending':
            continue
        if entry['slug'] == 'convnext':
            state.update(status='reused_verified', run_id='E015-convnext-independent-v1-control',
                         val_accuracy=947 / 1066, correct=947, val_examples=1066)
            persist()
            continue
        if entry['identifier'] in previous:
            prior = previous[entry['identifier']]
            prior_output = ROOT / 'outputs' / prior['run_id']
            verification = json.loads((prior_output / 'verification.json').read_text())
            catalog_entry = json.loads((prior_output / 'catalog_entry.json').read_text())
            if (catalog_entry['identifier'] != entry['identifier'] or
                    catalog_entry.get('revision') != entry.get('revision') or
                    not verification['all_validation_labels_match'] or
                    not verification['encoder_unchanged'] or
                    sha256(prior_output / 'best.pt') != verification['checkpoint_sha256']):
                raise ValueError('Prior completed identity or checkpoint verification differs')
            state.update(prior, status='reused_verified')
            persist()
            continue
        if time.time() >= deadline - 300:
            state.update(status='deferred_time', reason='Insufficient time remaining for a verified run')
            persist()
            continue
        try:
            seconds = profile(entry, fit, classes, args.batch_size)
            # Include fitting/validation extraction, another validation image reload,
            # 30% safety margin, plus five minutes for download/head fitting/artifact I/O.
            estimated = seconds * math.ceil((len(fit) + 2 * len(val)) / args.batch_size) * 1.3 + 300
            remaining = deadline - time.time()
            state.update(profile_batch_seconds=seconds, estimated_total_seconds=estimated)
            print(f'{entry["slug"]}: estimated {estimated / 60:.1f}m, remaining {remaining / 60:.1f}m', flush=True)
            if estimated > remaining - 600:
                state.update(status='deferred_time', reason='Profile estimate exceeds remaining budget with verification reserve')
                persist()
                continue
        except Exception:
            state.update(status='profile_failed', reason=traceback.format_exc())
            persist()
            continue
        run_id = f'{args.suite_id}-{entry["slug"]}'
        note = ROOT / 'experiments/notes' / f'{run_id}.md'
        if note.exists():
            raise ValueError('Child note already exists; do not replace another run reservation')
        note.write_text(f'# {run_id}\n\nPredeclared under D-E022 / {args.suite_id}.\n'
                        f'Owner: {args.owner}. Requested: {entry.get("requested_identifier")}.\n'
                        f'Actual checkpoint: {entry["identifier"]}. Authorized substitution: '
                        f'{entry.get("authorized_substitution", False)}.\n'
                        f'Pinned source: {entry.get("revision", entry.get("url"))}.\n'
                        'Same committed split/classes and fixed 30-epoch E013 head recipe; frozen encoder, published transforms.\n'
                        f'CPU threads {args.cpu_threads}, extraction batch {args.batch_size}.\n'
                        f'Profile estimate {estimated:.2f}s; hard deadline {args.deadline}.\n'
                        'No test fitting/inference. Save all results, source hashes and full validation reload.\n')
        child, provenance = reserve_run(run_id)
        config = recipe(entry, args.cpu_threads, args.batch_size)
        write_json(child / 'config.json', config)
        write_json(child / 'catalog_entry.json', entry)
        snapshot_sources(child)
        from importlib.metadata import version
        write_json(child / 'environment.json', {name: version(name) for name in ['torch', 'torchvision', 'timm', 'numpy', 'pandas']})
        row = result_row(run_id, args.owner, provenance, config['model']['architecture'],
                         config['model']['pretrained_weights'], 'D-E022')
        row['hypothesis'] = 'A different permitted pretrained setup improves frozen-feature scene classification'
        row['reference_run'] = 'E015-convnext-independent-v1-control'
        started = time.perf_counter()
        state.update(status='running', run_id=run_id)
        persist()
        try:
            BudgetLoader.deadline = deadline - 60
            with patch('src.train.DataLoader', BudgetLoader):
                metrics = run(config, child, provenance, torch.device('cpu'))
            write_json(child / 'metrics.json', metrics)
            model, transform, checkpoint = load_checkpoint(child / 'best.pt', torch.device('cpu'))
            dataset = SceneDataset(val, ROOT / 'data/images', classes, transform)
            loader = BudgetLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
            ids, targets, probabilities = predict_probabilities(model, loader, torch.device('cpu'))
            saved = pd.read_csv(child / 'val_predictions.csv', dtype={'id': str})
            expected = saved[['p_' + label for label in classes]].to_numpy()
            if ids != saved['id'].tolist() or not np.array_equal(probabilities.argmax(1), expected.argmax(1)):
                raise ValueError('Full-image saved-checkpoint labels differ')
            if not np.isfinite(probabilities).all():
                raise ValueError('Nonfinite full-image probabilities')
            np.testing.assert_allclose(probabilities, expected, atol=1e-5, rtol=0)
            verification = {'all_validation_labels_match': True,
                            'max_probability_difference': float(np.abs(probabilities - expected).max()),
                            'encoder_unchanged': metrics['encoder_verification']['unchanged'],
                            'checkpoint_sha256': sha256(child / 'best.pt')}
            write_json(child / 'verification.json', verification)
            row.update(status='completed', val_accuracy=metrics['val_accuracy'], val_examples=metrics['val_examples'])
            state.update(status='completed', val_accuracy=metrics['val_accuracy'], correct=metrics['correct'],
                         val_examples=metrics['val_examples'], best_epoch=metrics['best_epoch'])
            del model
            print(f'{entry["slug"]}: VERIFIED {metrics["correct"]}/{metrics["val_examples"]}', flush=True)
        except Exception as error:
            (child / 'failure.txt').write_text(traceback.format_exc())
            state.update(status='failed_resource' if isinstance(error, BudgetExpired) else 'failed', reason=str(error))
        finally:
            row['train_minutes'] = (time.perf_counter() - started) / 60
            append_result(row)
            persist()
            gc.collect()


if __name__ == '__main__':
    main()
