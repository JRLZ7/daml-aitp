"""Fit and reload normalized frozen-feature classifiers using the shared data API."""

import argparse
import json
from pathlib import Path
import time
import traceback
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .common import ROOT, choose_device, load_config, repo_path, sha256, write_json
from .dataset import SceneDataset, load_training_records
from .evaluate import save_validation
from .finetune import reserve_run, result_row, snapshot_sources
from .timm_models import restore
from .train import append_result, extract_features


def align_batch(batch, records, classes):
    features, targets, ids = batch
    if (len(ids) != len(set(ids)) or set(ids) != set(records['id']) or
            features.ndim != 2 or len(features) != len(ids) or len(targets) != len(ids)):
        raise ValueError('Feature cache IDs or dimensions differ from the shared split')
    lookup = {identifier: i for i, identifier in enumerate(ids)}
    order = torch.tensor([lookup[identifier] for identifier in records['id']])
    expected = torch.tensor([classes.index(label) for label in records['label']])
    if not torch.equal(targets[order], expected):
        raise ValueError('Feature cache target mapping differs')
    features = features[order].float()
    if not torch.isfinite(features).all() or (features.norm(dim=1) <= 1e-12).any():
        raise ValueError('Nonfinite or zero feature vectors')
    return features


def normalized_features(blocks):
    if not blocks or len({len(block) for block in blocks}) != 1:
        raise ValueError('Feature block row counts differ')
    for block in blocks:
        if not torch.isfinite(block).all() or (block.norm(dim=1) <= 1e-12).any():
            raise ValueError('Nonfinite or zero feature vectors')
    return torch.cat([F.normalize(block.float(), p=2, dim=1, eps=1e-12) for block in blocks], dim=1)


def export_coefficients(estimator, features, class_count):
    if not np.array_equal(estimator.classes_, np.arange(class_count)):
        raise ValueError('Classifier classes differ from the explicit class order')
    weight = torch.from_numpy(estimator.coef_.copy()).double()
    bias = torch.from_numpy(estimator.intercept_.copy()).double()
    if class_count == 2 and len(weight) == 1:
        weight = torch.cat([-weight / 2, weight / 2])
        bias = torch.cat([-bias / 2, bias / 2])
    probabilities = F.linear(features.double(), weight, bias).softmax(1).numpy()
    expected = estimator.predict_proba(features.double().numpy())
    np.testing.assert_allclose(probabilities, expected, rtol=0, atol=1e-10)
    if not np.array_equal(probabilities.argmax(1), expected.argmax(1)):
        raise ValueError('Exported classifier labels differ')
    return {'weight': weight, 'bias': bias}, probabilities


def load_component(spec, fit, val, classes, metadata):
    checkpoint_path = repo_path(spec['checkpoint'])
    cache_dir = repo_path(spec['cache_directory'])
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint['classes'] != classes or checkpoint['split_metadata'] != metadata:
        raise ValueError('Component checkpoint class order or split differs')
    files = [checkpoint_path]
    if spec['cache_format'] == 'features_pt':
        path = cache_dir / 'features.pt'
        cache = torch.load(path, map_location='cpu', weights_only=True)
        if spec.get('require_checkpoint_hash') or 'encoder_checkpoint_sha256' in cache:
            if cache.get('encoder_checkpoint_sha256') != sha256(checkpoint_path):
                raise ValueError('Feature cache belongs to a different encoder checkpoint')
        if (cache['classes'] != classes or cache['split_metadata'] != metadata or
                cache['preprocessing'] != checkpoint['preprocessing'] or
                cache['source'] != checkpoint['pretrained_source']):
            raise ValueError('Component cache provenance differs from checkpoint')
        batches = cache['batches']
        files.append(path)
    elif spec['cache_format'] == 'split_pooled':
        cache = json.loads((cache_dir / 'activation_cache.json').read_text())
        if (cache['classes'] != classes or cache['split_metadata'] != metadata or
                cache['preprocessing'] != checkpoint['preprocessing'] or
                cache['pretrained_source'] != checkpoint['pretrained_source']):
            raise ValueError('Component cache provenance differs from checkpoint')
        control_metrics = json.loads((checkpoint_path.parent / 'metrics.json').read_text())
        if (control_metrics.get('parent_run') != cache_dir.name or
                control_metrics['checkpoint_sha256'] != sha256(checkpoint_path)):
            raise ValueError('Pooled features require their original immutable frozen control')
        batches = {}
        for name in ['train', 'validation']:
            path = cache_dir / f'{name}_pooled.pt'
            batches[name] = torch.load(path, map_location='cpu', weights_only=True)
            files.append(path)
    else:
        raise ValueError('Unsupported feature-cache format')
    blocks = [align_batch(batches[name], records, classes)
              for name, records in [('train', fit), ('validation', val)]]
    return checkpoint, blocks, {str(path): sha256(path) for path in files}


def train(args):
    config = load_config(args.config)
    head = config['head']
    if (head['normalization'] != 'per_image_per_component_l2' or
            head['selection'] != 'accuracy_then_log_loss_then_smaller_C'):
        raise ValueError('Unsupported fusion normalization/selection recipe')
    if (not head['C_values'] or any(value <= 0 for value in head['C_values']) or
            len(head['C_values']) != len(set(head['C_values']))):
        raise ValueError('Regularization candidates must be positive')
    output, provenance = reserve_run(args.run_id)
    snapshot_sources(output)
    write_json(output / 'config.json', config)
    suite_started = time.perf_counter()
    try:
        torch.set_num_threads(head['cpu_threads'])
        fit, val, classes, metadata = load_training_records(
            repo_path(config['data']['directory']), repo_path(config['data']['split_directory']))
        components, fitting, validation, hashes = [], [], [], {}
        for spec in config['components']:
            checkpoint, blocks, sources = load_component(spec, fit, val, classes, metadata)
            components.append(checkpoint)
            fitting.append(blocks[0])
            validation.append(blocks[1])
            hashes.update(sources)
        if len(components) != 2:
            raise ValueError('This predeclared comparison requires exactly two components')
        targets_fit = np.asarray([classes.index(label) for label in fit['label']])
        targets_val = np.asarray([classes.index(label) for label in val['label']])
        write_json(output / 'input_sha256.json', hashes)
        rows, winners = [], {}
        for representation, count in [('control', 1), ('fusion', 2)]:
            x_fit = normalized_features(fitting[:count])
            x_val = normalized_features(validation[:count])
            candidates = []
            for c in head['C_values']:
                suffix = format(c, 'g').replace('.', 'p')
                run_id = f'{args.run_id}-{representation}-C{suffix}'
                child = output / run_id
                child.mkdir()
                row = result_row(run_id, args.owner, provenance, 'normalized_frozen_features',
                                 ';'.join(component['pretrained_weights'] for component in components[:count]), 'D-E019')
                row.update(hypothesis='Joint normalized features improve over normalized ConvNeXt features',
                           reference_run='E015-convnext-independent-v1-control',
                           notes_path=f'experiments/notes/{args.run_id}.md',
                           config_path=str((child / 'config.json').relative_to(ROOT)),
                           artifacts_path=str(child.relative_to(ROOT)))
                started = time.perf_counter()
                write_json(child / 'config.json', {**config, 'representation': representation, 'C': c})
                estimator = LogisticRegression(C=c, solver='lbfgs', max_iter=head['max_iter'],
                                               tol=head['tol'], random_state=head['seed'])
                with warnings.catch_warnings(record=True) as captured, threadpool_limits(limits=head['cpu_threads']):
                    warnings.simplefilter('always', ConvergenceWarning)
                    # Keep solver and exported head arithmetic explicitly float64.
                    estimator.fit(x_fit.double().numpy(), targets_fit)
                    coefficients, probabilities = export_coefficients(estimator, x_val, len(classes))
                    train_accuracy = float(estimator.score(x_fit.double().numpy(), targets_fit))
                metrics = save_validation(child, val['id'].tolist(), targets_val, probabilities, classes)
                loss = float(-np.log(np.clip(probabilities[np.arange(len(targets_val)), targets_val], 1e-15, 1)).mean())
                metrics.update(C=c, val_log_loss=loss, train_accuracy=train_accuracy,
                               converged=not any(issubclass(w.category, ConvergenceWarning) for w in captured),
                               warnings=[str(w.message) for w in captured], iterations=estimator.n_iter_.tolist())
                write_json(child / 'metrics.json', metrics)
                torch.save(coefficients, child / 'head.pt')
                row.update(status='completed', val_accuracy=metrics['val_accuracy'], val_examples=len(val),
                           train_minutes=(time.perf_counter() - started) / 60)
                append_result(row)
                rows.append({'run_id': run_id, 'representation': representation, **metrics})
                candidates.append((metrics, coefficients, child))
                print(rows[-1], flush=True)
            eligible = [item for item in candidates if item[0]['converged']]
            if not eligible:
                raise ValueError('No classifier converged within the predeclared iteration limit')
            metrics, coefficients, child = min(eligible, key=lambda item: (-item[0]['val_accuracy'], item[0]['val_log_loss'], item[0]['C']))
            artifact = {'format_version': 1, 'architecture': 'frozen_feature_fusion',
                        'classes': classes, 'split_metadata': metadata, 'head_state': coefficients,
                        'component_checkpoints': components[:count],
                        'normalization': {'policy': 'per_image_per_component_l2', 'eps': 1e-12,
                                          'dimensions': [block.shape[1] for block in fitting[:count]]},
                        'selected_C': metrics['C'], 'config': config, 'provenance': provenance,
                        'input_sha256': hashes}
            path = output / f'{representation}-best.pt'
            torch.save(artifact, path)
            winners[representation] = {'checkpoint': str(path), 'sha256': sha256(path),
                                       'candidate': child.name, **metrics}
        pd.DataFrame(rows).to_csv(output / 'comparison.csv', index=False)
        write_json(output / 'selection.json', winners)
    except Exception:
        (output / 'failure.txt').write_text(traceback.format_exc())
        row = result_row(args.run_id, args.owner, provenance, 'normalized_frozen_features',
                         ';'.join(spec['checkpoint'] for spec in config['components']), 'D-E019')
        row.update(hypothesis='Bounded normalized feature-fusion suite',
                   train_minutes=(time.perf_counter() - suite_started) / 60)
        append_result(row)
        raise


@torch.inference_mode()
def infer(checkpoint, records, image_root, device, batch_size):
    if (checkpoint['architecture'] != 'frozen_feature_fusion' or
            checkpoint['normalization']['policy'] != 'per_image_per_component_l2' or
            checkpoint['normalization']['eps'] != 1e-12):
        raise ValueError('Unsupported fusion artifact')
    classes = checkpoint['classes']
    blocks = []
    expected_ids = records['id'].tolist()
    for component in checkpoint['component_checkpoints']:
        if component['classes'] != classes or component['split_metadata'] != checkpoint['split_metadata']:
            raise ValueError('Fusion component metadata differs')
        model, transform, _ = restore(component, device)
        dataset = SceneDataset(records, image_root, classes, transform)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        features, _, ids = extract_features(model.encoder, loader, device, 'Fusion features')
        if ids != expected_ids:
            raise ValueError('Fusion inference ID order differs')
        blocks.append(features)
        del model
    if [block.shape[1] for block in blocks] != checkpoint['normalization']['dimensions']:
        raise ValueError('Fusion feature dimensions differ')
    head = checkpoint['head_state']
    probabilities = F.linear(normalized_features(blocks).double(), head['weight'], head['bias']).softmax(1).numpy()
    if not np.isfinite(probabilities).all():
        raise ValueError('Nonfinite fusion predictions')
    return expected_ids, probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    fitting = commands.add_parser('train')
    fitting.add_argument('--config', type=Path, default=ROOT / 'configs/feature_fusion.yaml')
    fitting.add_argument('--run-id', required=True)
    fitting.add_argument('--owner', required=True)
    evaluation = commands.add_parser('evaluate')
    evaluation.add_argument('--checkpoint', type=Path, required=True)
    evaluation.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    evaluation.add_argument('--split-dir', type=Path, default=ROOT / 'splits')
    evaluation.add_argument('--output-dir', type=Path, required=True)
    evaluation.add_argument('--batch-size', type=int, default=8)
    evaluation.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    args = parser.parse_args()
    if args.command == 'train':
        train(args)
        return
    if args.batch_size < 1:
        parser.error('Batch size must be positive')
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    _, val, classes, metadata = load_training_records(args.data_dir, args.split_dir)
    if checkpoint['classes'] != classes or checkpoint['split_metadata'] != metadata:
        raise ValueError('Fusion class order or validation split differs')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    ids, probabilities = infer(checkpoint, val, args.data_dir / 'images', choose_device(args.device), args.batch_size)
    targets = np.asarray([classes.index(label) for label in val['label']])
    metrics = save_validation(args.output_dir, ids, targets, probabilities, classes)
    write_json(args.output_dir / 'evaluation.json', {**metrics, 'checkpoint_sha256': sha256(args.checkpoint)})
    print(metrics)


if __name__ == '__main__':
    main()
