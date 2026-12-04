"""Fitting-only category reliability weights and descriptive category diagnostics."""

import argparse
import gc
import joblib
import json
from pathlib import Path
import time
import traceback
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .classifier_screen import build_classifier, probabilities
from .common import ROOT, load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import load_component, normalized_features
from .regularization import paired_comparison
from .train import append_result
from .voting import infer_members


def category_statistics(targets, predicted, class_count):
    confusion = np.zeros((class_count, class_count), dtype=np.int64)
    np.add.at(confusion, (targets, predicted), 1)
    tp = confusion.diagonal()
    support, predicted_count = confusion.sum(1), confusion.sum(0)
    precision = np.divide(tp, predicted_count, out=np.zeros(class_count, dtype=float), where=predicted_count > 0)
    recall = np.divide(tp, support, out=np.zeros(class_count, dtype=float), where=support > 0)
    f1 = np.divide(2 * tp, support + predicted_count, out=np.zeros(class_count, dtype=float),
                   where=(support + predicted_count) > 0)
    return confusion, {'tp': tp, 'support': support, 'predicted_count': predicted_count,
                       'precision': precision, 'recall': recall, 'f1': f1}


def learn_weights(oof, targets, prior_strength=32, power=4):
    values = np.asarray(oof)
    if values.ndim != 3 or not np.isfinite(values).all() or prior_strength <= 0 or power <= 0:
        raise ValueError('Invalid OOF values or smoothing parameters')
    qualities = []
    for array in values:
        predicted = array.argmax(1)
        _, stats = category_statistics(targets, predicted, values.shape[2])
        accuracy = float((predicted == targets).mean())
        quality = (2 * stats['tp'] + prior_strength * accuracy) / (
            stats['support'] + stats['predicted_count'] + prior_strength)
        qualities.append(quality)
    powered = np.asarray(qualities) ** power
    if (powered.sum(0) <= 0).any():
        raise ValueError('OOF models have no category reliability')
    return powered / powered.sum(0), np.asarray(qualities)


def weighted_probabilities(arrays, weights):
    values, weights = np.asarray(arrays), np.asarray(weights)
    if (values.ndim != 3 or weights.shape != (values.shape[0], values.shape[2]) or
            not np.isfinite(values).all() or not np.isfinite(weights).all() or
            (values < 0).any() or (weights < 0).any() or
            not np.allclose(values.sum(2), 1., rtol=0, atol=1e-5) or
            not np.allclose(weights.sum(0), 1., rtol=0, atol=1e-8)):
        raise ValueError('Category weight dimensions or distributions differ')
    scores = (values * weights[:, None, :]).sum(0)
    if (scores.sum(1) <= 0).any():
        raise ValueError('Category scores have no positive mass')
    return scores / scores.sum(1, keepdims=True)


def neural_oof(values, targets, fitting, heldout, epochs, class_count, seed):
    torch.manual_seed(seed)
    head = nn.Linear(values.shape[1], class_count)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.0001)
    loader = DataLoader(TensorDataset(values[fitting], torch.from_numpy(targets[fitting])),
                        batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(seed))
    losses = []
    for _ in range(epochs):
        total = 0.
        for batch, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(head(batch), labels)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(labels)
        losses.append(total / len(fitting))
    with torch.inference_mode():
        result = head(values[heldout]).softmax(1).numpy()
    return result, losses


def local_calibrated_clone(bundle, classes, metadata, dimensions, seed):
    if (bundle['classes'] != classes or bundle['split_metadata'] != metadata or
            bundle['normalization'] != 'per_image_l2' or bundle['feature_dimensions'] != dimensions or
            not isinstance(bundle['classifier'], CalibratedClassifierCV)):
        raise ValueError('Saved OOF classifier metadata or type differs')
    # Saved calibration CV may contain full-fitting row indices: rebuild locally.
    return clone(bundle['classifier']).set_params(cv=StratifiedKFold(3, shuffle=True, random_state=seed))


def save_comparison(output, ids, targets, arrays, weights, classes):
    output.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for mode, predicted in [('equal', np.mean(arrays, 0)),
                             ('weighted', weighted_probabilities(arrays, weights))]:
        folder = output / mode
        folder.mkdir()
        metrics[mode] = save_validation(folder, ids, targets, predicted, classes)
    equal = pd.read_csv(output / 'equal/val_predictions.csv', dtype={'id': str})
    weighted = pd.read_csv(output / 'weighted/val_predictions.csv', dtype={'id': str})
    metrics['weighted']['paired_vs_equal'] = paired_comparison(equal, weighted)
    for mode in metrics:
        write_json(output / mode / 'metrics.json', metrics[mode])
    write_json(output / 'comparison.json', metrics)
    return metrics


def diagnose(output, validation, classes, extra):
    paths = dict(extra)
    for suite in ['E022-architecture-screen-v1', 'E023-architecture-completion-v1']:
        path = ROOT / 'outputs' / suite / 'status.json'
        if path.exists():
            for item in json.loads(path.read_text()):
                if item['status'] in ('completed', 'reused_verified'):
                    paths[item['run_id']] = ROOT / 'outputs' / item['run_id'] / 'val_predictions.csv'
    for identifier in ['E015-convnext-independent-v1', 'E017-deit3-independent-v1',
                       'E024-linear-svm-search-v1', 'E026-finetuned-linear-svm-search-v1']:
        paths[identifier] = ROOT / 'outputs' / identifier / 'val_predictions.csv'
    for mode in ['soft', 'hard']:
        paths[f'E027-ensemble-{mode}'] = ROOT / 'outputs/E027-three-model-voting-v1' / mode / 'val_predictions.csv'
    targets = np.asarray([classes.index(label) for label in validation['label']])
    rows, confusions, summaries = [], [], []
    seen_paths = set()
    for name, path in paths.items():
        if not path.exists() or path.resolve() in seen_paths:
            continue
        seen_paths.add(path.resolve())
        frame = pd.read_csv(path, dtype={'id': str})
        if not frame['id'].is_unique or set(frame['id']) != set(validation['id']):
            raise ValueError('Diagnostic IDs differ')
        frame = frame.set_index('id').loc[validation['id']]
        if frame['true_label'].tolist() != validation['label'].tolist():
            raise ValueError('Diagnostic labels differ')
        predicted = np.asarray([classes.index(label) for label in frame['pred_label']])
        matrix, stats = category_statistics(targets, predicted, len(classes))
        for index, label in enumerate(classes):
            rows.append({'model': name, 'category': label, **{key: float(value[index])
                         for key, value in stats.items()}})
        for true_index, predicted_index in zip(*np.nonzero(matrix)):
            if true_index != predicted_index:
                confusions.append({'model': name, 'true_category': classes[true_index],
                                   'predicted_category': classes[predicted_index],
                                   'examples': int(matrix[true_index, predicted_index])})
        order = sorted(range(len(classes)), key=lambda index: (-stats['f1'][index], classes[index]))
        summaries.append({'model': name, 'accuracy': float((targets == predicted).mean()),
                          'strongest_f1': ', '.join(classes[index] for index in order[:3]),
                          'weakest_f1': ', '.join(classes[index] for index in reversed(order[-3:]))})
    pd.DataFrame(rows).to_csv(output / 'validation_category_diagnostics.csv', index=False)
    pd.DataFrame(confusions).to_csv(output / 'validation_confusions.csv', index=False)
    pd.DataFrame(summaries).to_csv(output / 'model_strengths_weaknesses.csv', index=False)


def train(args):
    config = load_config(args.config)
    output, provenance = reserve_run(args.run_id)
    started = time.perf_counter()
    rows = []
    try:
        snapshot_sources(output)
        write_json(output / 'config.json', config)
        torch.set_num_threads(config['cpu_threads'])
        fit, validation, classes, metadata = load_training_records(repo_path(config['data_directory']),
                                                                  repo_path(config['split_directory']))
        targets = np.asarray([classes.index(label) for label in fit['label']])
        folds = list(StratifiedKFold(config['folds'], shuffle=True, random_state=config['seed']).split(fit, targets))
        partitions = []
        for index, (fitting, heldout) in enumerate(folds):
            fitting_ids, heldout_ids = fit['id'].iloc[fitting].tolist(), fit['id'].iloc[heldout].tolist()
            if set(fitting_ids) & set(heldout_ids) or (set(fitting_ids) | set(heldout_ids)) & set(validation['id']):
                raise ValueError('OOF partition leakage')
            partitions.append({'fold': index, 'fitting_ids': fitting_ids, 'heldout_ids': heldout_ids})
        write_json(output / 'fitting_oof_folds.json', partitions)
        oof, hashes, folds_report = [], {}, []
        for member in config['members']:
            checkpoint, blocks, component_hashes = load_component(member['component'], fit, validation, classes, metadata)
            hashes.update(component_hashes)
            values = blocks[0]
            template = None
            if member.get('refit_saved_classifier'):
                path = repo_path(member['checkpoint'])
                bundle = joblib.load(path)
                if any(bundle['input_sha256'].get(path) != digest for path, digest in component_hashes.items()):
                    raise ValueError('Saved OOF classifier feature provenance differs')
                template = local_calibrated_clone(bundle, classes, metadata, values.shape[1], config['seed'])
                hashes[str(path)] = sha256(path)
                del bundle
            predictions = np.full((len(fit), len(classes)), np.nan)
            coverage = np.zeros(len(fit), dtype=int)
            for index, (fitting, heldout) in enumerate(folds):
                print(f'OOF {member["name"]} fold {index + 1}/{len(folds)}', flush=True)
                with warnings.catch_warnings(record=True) as captured, threadpool_limits(limits=config['cpu_threads']):
                    warnings.simplefilter('always')
                    if member['backend'] == 'sklearn':
                        features = normalized_features([values]).double().numpy()
                        model = clone(template) if template is not None else build_classifier('linear_svm', config['seed'], 3)
                        model.fit(features[fitting], targets[fitting])
                        current = probabilities(model, features[heldout], len(classes))
                        losses = []
                    else:
                        current, losses = neural_oof(values, targets, fitting, heldout,
                                                     member['head_epochs'], len(classes), config['seed'])
                if any(issubclass(item.category, ConvergenceWarning) for item in captured):
                    raise ValueError('OOF SVM did not converge')
                predictions[heldout] = current
                coverage[heldout] += 1
                folds_report.append({'model': member['name'], 'fold': index,
                                     'heldout_accuracy': float((current.argmax(1) == targets[heldout]).mean()),
                                     'training_losses': losses, 'warnings': [str(item.message) for item in captured]})
                write_json(output / 'fold_results.json', folds_report)
            if not np.isfinite(predictions).all() or not (coverage == 1).all():
                raise ValueError('Incomplete OOF coverage')
            frame = pd.DataFrame(predictions, columns=['p_' + label for label in classes])
            frame.insert(0, 'true_label', fit['label'].tolist())
            frame.insert(0, 'id', fit['id'].tolist())
            frame.to_csv(output / f'{member["name"]}_fitting_oof_predictions.csv', index=False)
            oof.append(predictions)
            del checkpoint, blocks, values
            gc.collect()
        weights, quality = learn_weights(oof, targets, config['prior_strength'], config['power'])
        # Persist all training-derived weights before reading validation predictions/diagnostics.
        weight_data = {'classes': classes, 'members': [member['name'] for member in config['members']],
                       'weights': weights.tolist(), 'quality': quality.tolist(),
                       'scope': 'fitting_only_oof', 'prior_strength': config['prior_strength'], 'power': config['power']}
        write_json(output / 'weights.json', weight_data)
        pd.DataFrame(weights.T, index=classes, columns=weight_data['members']).rename_axis('category').to_csv(output / 'weights.csv')
        write_json(output / 'input_sha256.json', hashes)
        members = [{**member, 'checkpoint_sha256': sha256(repo_path(member['checkpoint'])),
                    'predictions_sha256': sha256(repo_path(member['predictions']))} for member in config['members']]
        manifest = {'classes': classes, 'split_metadata': metadata, 'config': config, 'members': members,
                    'weights': weights.tolist(), 'weights_sha256': sha256(output / 'weights.json')}
        write_json(output / 'manifest.json', manifest)
        ids, y_val, arrays = load_prediction_arrays([repo_path(member['predictions']) for member in members], validation, classes)
        results = save_comparison(output, ids, y_val, arrays, weights, classes)
        diagnose(output, validation, classes, [(member['name'], repo_path(member['predictions'])) for member in members])
        for mode, metrics in results.items():
            row = result_row(f'{args.run_id}-{mode}', args.owner, provenance, f'category_voting_{mode}',
                             ';'.join(weight_data['members']), config.get('decision_id', 'D-E028'))
            row.update(status='completed', val_accuracy=metrics['val_accuracy'], val_examples=len(validation),
                       reference_run=config.get('reference_run', 'E028-category-voting-v1-equal'),
                       hypothesis='Fitting-only category weights combine completed frozen models',
                       notes_path=f'experiments/notes/{args.run_id}.md', artifacts_path=f'outputs/{args.run_id}/{mode}',
                       config_path=f'outputs/{args.run_id}/config.json')
            rows.append(row)
        print(results, flush=True)
    except Exception:
        (output / 'failure.txt').write_text(traceback.format_exc())
        rows = [result_row(args.run_id, args.owner, provenance, 'category_voting', str(args.config), config.get('decision_id', 'D-E028'))]
        raise
    finally:
        for row in rows:
            row['train_minutes'] = (time.perf_counter() - started) / 60
            append_result(row)


def reused_verified_members(directories, manifest, records, classes, metadata):
    available, inputs = {}, {}
    for directory in directories:
        directory = Path(directory)
        proof_path = directory/'full-image-recheck/verification.json'
        proof = json.loads(proof_path.read_text())
        inputs[str(proof_path)] = sha256(proof_path)
        if (directory/'manifest.json').exists():
            path = directory/'manifest.json'
            base = json.loads(path.read_text())
            weights_path = directory/'weights.json'
            values_path = directory/'full-image-recheck/member_probabilities.npz'
            if (not proof['all_member_labels_match'] or not proof['both_ensemble_labels_match'] or
                    base['classes'] != classes or base['split_metadata'] != metadata or
                    proof['manifest_sha256'] != sha256(path) or proof['weights_sha256'] != sha256(weights_path) or
                    base['weights_sha256'] != sha256(weights_path) or
                    proof['member_probabilities_sha256'] != sha256(values_path)):
                raise ValueError('Reused category image verification differs')
            with np.load(values_path, allow_pickle=False) as stored:
                if (stored['ids'].tolist() != records.id.tolist() or stored['classes'].tolist() != classes or
                        stored['checkpoint_sha256'].tolist() != [member['checkpoint_sha256'] for member in base['members']]):
                    raise ValueError('Reused category rows/classes/checkpoints differ')
                arrays = stored['probabilities'].copy()
            weighted_probabilities(arrays, np.asarray(base['weights']))
            for member, values in zip(base['members'], arrays):
                checkpoint = repo_path(member['checkpoint'])
                if sha256(checkpoint) != member['checkpoint_sha256']:
                    raise ValueError('Reused category checkpoint changed')
                inputs[str(checkpoint)] = member['checkpoint_sha256']
                available[member['checkpoint_sha256']] = values
            for source in [path, weights_path, values_path]:
                inputs[str(source)] = sha256(source)
        else:
            checkpoint = directory/'best_bundle.joblib'
            digest = sha256(checkpoint)
            values_path = directory/'full-image-recheck/val_predictions.csv'
            metrics_path = directory/'metrics.json'
            metrics = json.loads(metrics_path.read_text())
            if (not proof['all_validation_labels_match'] or not proof['all_ids_targets_classes_match'] or
                    proof['bundle_sha256'] != digest or metrics['bundle_sha256'] != digest or
                    proof['fresh_predictions_sha256'] != sha256(values_path)):
                raise ValueError('Reused classifier image verification differs')
            _, _, arrays = load_prediction_arrays([values_path], records, classes)
            available[digest] = arrays[0]
            for source in [checkpoint, values_path, metrics_path]:
                inputs[str(source)] = sha256(source)
    arrays = []
    for member in manifest['members']:
        digest = member['checkpoint_sha256']
        if digest not in available or sha256(repo_path(member['checkpoint'])) != digest:
            raise ValueError('Verified image sources do not cover unchanged ensemble members')
        arrays.append(available[digest])
    return arrays, inputs


def verify_images(args):
    manifest = json.loads(args.manifest.read_text())
    if sha256(args.manifest.parent / 'weights.json') != manifest['weights_sha256']:
        raise ValueError('Category weights changed')
    _, records, classes, metadata = load_training_records(repo_path(manifest['config']['data_directory']),
                                                         repo_path(manifest['config']['split_directory']))
    if classes != manifest['classes'] or metadata != manifest['split_metadata']:
        raise ValueError('Category ensemble split/classes differ')
    if args.output_dir.exists():
        raise ValueError('Verification output exists')
    torch.set_num_threads(args.cpu_threads)
    reused = {}
    if getattr(args, 'reuse_verified_dirs', None):
        arrays, reused = reused_verified_members(args.reuse_verified_dirs, manifest, records, classes, metadata)
    else:
        arrays = infer_members(manifest, records, repo_path(manifest['config']['data_directory']) / 'images', args.batch_size)
    paths = [repo_path(member['predictions']) for member in manifest['members']]
    for member, path in zip(manifest['members'], paths):
        if sha256(path) != member['predictions_sha256']:
            raise ValueError('Member predictions changed')
    ids, targets, cached = load_prediction_arrays(paths, records, classes)
    for fresh, expected in zip(arrays, cached):
        np.testing.assert_allclose(fresh, expected, rtol=0, atol=1e-5)
        if not np.array_equal(fresh.argmax(1), expected.argmax(1)):
            raise ValueError('Full-image member labels differ')
    weights = np.asarray(manifest['weights'])
    for method in [lambda values: np.mean(values, 0), lambda values: weighted_probabilities(values, weights)]:
        if not np.array_equal(method(arrays).argmax(1), method(cached).argmax(1)):
            raise ValueError('Full-image category ensemble labels differ')
    results = save_comparison(args.output_dir, ids, targets, arrays, weights, classes)
    np.savez_compressed(args.output_dir / 'member_probabilities.npz', probabilities=np.asarray(arrays),
                        ids=np.asarray(ids), classes=np.asarray(classes),
                        checkpoint_sha256=np.asarray([member['checkpoint_sha256'] for member in manifest['members']]))
    if any(sha256(Path(path)) != digest for path, digest in reused.items()):
        raise ValueError('Reused image verification source changed during execution')
    write_json(args.output_dir / 'verification.json', {'all_member_labels_match': True, 'both_ensemble_labels_match': True,
               'reused_verified_source_sha256': reused,
               'scope': 'Reused unchanged actual-image-verified member outputs' if reused else 'Reloaded checkpoints on actual images',
               'manifest_sha256': sha256(args.manifest), 'weights_sha256': manifest['weights_sha256'],
               'member_probabilities_sha256': sha256(args.output_dir / 'member_probabilities.npz'),
               'member_max_probability_differences': [float(np.abs(a-b).max()) for a,b in zip(arrays,cached)]})
    print(results, flush=True)


def checked_manifest(path):
    path = Path(path)
    manifest = json.loads(path.read_text())
    proof = json.loads((path.parent/'full-image-recheck/verification.json').read_text())
    if (not proof['all_member_labels_match'] or not proof['both_ensemble_labels_match'] or
            proof['manifest_sha256'] != sha256(path) or
            proof['weights_sha256'] != manifest['weights_sha256'] or
            sha256(path.parent/'weights.json') != manifest['weights_sha256']):
        raise ValueError('Category prediction requires unchanged, image-verified manifest/weights')
    return manifest


def predict(args):
    manifest = checked_manifest(args.manifest)
    data = args.data_dir or repo_path(manifest['config']['data_directory'])
    classes = pd.read_csv(data/'classes.csv')['label'].tolist()
    if classes != manifest['classes'] or args.output.exists():
        raise ValueError('Category prediction classes or output differ')
    records = pd.read_csv(data/'test.csv', dtype=str)[['id', 'file_path']]
    sample = pd.read_csv(data/'sample_submission.csv', dtype=str)
    if (list(sample.columns) != ['id', 'label'] or not records.id.is_unique or not sample.id.is_unique or
            set(records.id) != set(sample.id)):
        raise ValueError('Invalid category prediction test/sample IDs')
    torch.set_num_threads(args.cpu_threads)
    arrays = infer_members(manifest, records, data/'images', args.batch_size)
    values = weighted_probabilities(arrays, np.asarray(manifest['weights'])) if args.mode == 'weighted' else np.mean(arrays, 0)
    labels = pd.Series([classes[index] for index in values.argmax(1)], index=records.id)
    result = pd.DataFrame({'id': sample.id, 'label': sample.id.map(labels)})
    if result.isna().any().any():
        raise ValueError('Incomplete category predictions')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f'Saved {len(result)} predictions to {args.output}; nothing uploaded.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    training = commands.add_parser('train')
    training.add_argument('--config', type=Path, required=True)
    training.add_argument('--run-id', required=True)
    training.add_argument('--owner', required=True)
    verifying = commands.add_parser('verify-images')
    verifying.add_argument('--manifest', type=Path, required=True)
    verifying.add_argument('--output-dir', type=Path, required=True)
    verifying.add_argument('--batch-size', type=int, default=8)
    verifying.add_argument('--cpu-threads', type=int, default=4)
    verifying.add_argument('--reuse-verified-dirs', type=Path, nargs='+')
    predicting = commands.add_parser('predict')
    predicting.add_argument('--manifest', type=Path, required=True)
    predicting.add_argument('--data-dir', type=Path)
    predicting.add_argument('--output', type=Path, required=True)
    predicting.add_argument('--mode', choices=['equal', 'weighted'], default='weighted')
    predicting.add_argument('--batch-size', type=int, default=4)
    predicting.add_argument('--cpu-threads', type=int, default=2)
    args = parser.parse_args()
    if args.command == 'train':
        train(args)
    else:
        if args.batch_size < 1 or args.cpu_threads < 1:
            parser.error('Batch size and CPU threads must be positive')
        predict(args) if args.command == 'predict' else verify_images(args)


if __name__ == '__main__':
    main()
