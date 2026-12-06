"""Compare fixed sklearn classifiers on verified frozen features and export a bundle."""

import argparse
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC
from threadpoolctl import threadpool_limits
import torch
from torch.utils.data import DataLoader

from .common import ROOT, choose_device, load_config, repo_path, sha256, write_json
from .context_views import context_transform
from .dataset import SceneDataset, load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import load_component, normalized_features
from .regularization import paired_comparison
from .timm_models import restore
from .train import append_result, extract_features


def build_classifier(name, seed=42, folds=3):
    margin = {
        'linear_svm': lambda: LinearSVC(C=1., dual='auto', max_iter=10000, random_state=seed),
        'rbf_svm': lambda: SVC(C=10., kernel='rbf', gamma='scale', cache_size=512, random_state=seed),
        'ridge': lambda: RidgeClassifier(alpha=1., solver='auto'),
    }
    if name in margin:
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        return CalibratedClassifierCV(margin[name](), method='sigmoid', cv=cv, ensemble=False, n_jobs=1)
    if name == 'extra_trees':
        return ExtraTreesClassifier(n_estimators=200, max_features='sqrt', min_samples_leaf=2,
                                    random_state=seed, n_jobs=1)
    if name in ('knn5', 'knn15'):
        return KNeighborsClassifier(n_neighbors=int(name[3:]), weights='distance',
                                    metric='cosine', algorithm='brute', n_jobs=1)
    raise ValueError(f'Unsupported classifier: {name}')


def probabilities(model, values, class_count):
    if not np.array_equal(model.classes_, np.arange(class_count)):
        raise ValueError('Classifier class order differs')
    result = model.predict_proba(values)
    if (result.shape != (len(values), class_count) or not np.isfinite(result).all() or
            (result < 0).any() or not np.allclose(result.sum(1), 1., atol=1e-8, rtol=0)):
        raise ValueError('Invalid classifier probability distributions')
    if not np.array_equal(result.argmax(1), model.predict(values)):
        raise ValueError('Classifier labels disagree with exported probabilities')
    return result


def train(args):
    config = load_config(args.config)
    output, provenance = reserve_run(args.run_id)
    snapshot_sources(output)
    write_json(output / 'config.json', config)
    (output / 'environment.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    started_suite = time.perf_counter()
    try:
        torch.set_num_threads(config['cpu_threads'])
        fit, val, classes, metadata = load_training_records(
            repo_path(config['data']['directory']), repo_path(config['data']['split_directory']))
        encoder, blocks, hashes = load_component(config['component'], fit, val, classes, metadata)
        x_fit, x_val = [normalized_features([block]).double().numpy() for block in blocks]
        y_fit = np.asarray([classes.index(label) for label in fit['label']])
        y_val = np.asarray([classes.index(label) for label in val['label']])
        reference = pd.read_csv(repo_path(config['component']['checkpoint']).parent / 'val_predictions.csv', dtype={'id': str})
        folds = StratifiedKFold(n_splits=config['calibration_folds'], shuffle=True, random_state=config['seed'])
        calibration = []
        for index, (fitting, heldout) in enumerate(folds.split(x_fit, y_fit)):
            fitting_ids = fit['id'].iloc[fitting].tolist()
            heldout_ids = fit['id'].iloc[heldout].tolist()
            if (set(fitting_ids) & set(heldout_ids) or
                    (set(fitting_ids) | set(heldout_ids)) & set(val['id'])):
                raise ValueError('Calibration partition leakage')
            calibration.append({'fold': index, 'fitting_ids': fitting_ids, 'calibration_ids': heldout_ids})
        write_json(output / 'calibration_folds.json', calibration)
        write_json(output / 'input_sha256.json', hashes)
        rows, candidates = [], []
        for order, name in enumerate(config['models']):
            run_id = f'{args.run_id}-{name}'
            child = output / run_id
            child.mkdir()
            row = result_row(run_id, args.owner, provenance, name, encoder['pretrained_weights'], 'D-E020')
            row.update(hypothesis='Alternative classifiers improve frozen ConvNeXt generalization',
                       reference_run='E015-convnext-independent-v1-control',
                       notes_path=f'experiments/notes/{args.run_id}.md',
                       config_path=str((child / 'config.json').relative_to(ROOT)), artifacts_path=str(child.relative_to(ROOT)))
            started = time.perf_counter()
            try:
                model = build_classifier(name, config['seed'], config['calibration_folds'])
                write_json(child / 'config.json', {**config, 'classifier': name, 'estimator': repr(model)})
                print(f'Fitting {name}', flush=True)
                with warnings.catch_warnings(record=True) as captured, threadpool_limits(limits=config['cpu_threads']):
                    warnings.simplefilter('always')
                    model.fit(x_fit, y_fit)
                    predicted = probabilities(model, x_val, len(classes))
                    train_accuracy = float(model.score(x_fit, y_fit))
                metrics = save_validation(child, val['id'].tolist(), y_val, predicted, classes)
                metrics.update(classifier=name, train_accuracy=train_accuracy,
                               val_log_loss=float(-np.log(np.clip(predicted[np.arange(len(y_val)), y_val], 1e-15, 1)).mean()),
                               warnings=[str(w.message) for w in captured])
                head = {'classifier': model, 'classes': classes, 'split_metadata': metadata,
                        'normalization': 'per_image_l2', 'feature_dimensions': x_fit.shape[1],
                        'encoder_checkpoint_path': config['component']['checkpoint'], 'input_sha256': hashes,
                        'config': config, 'provenance': provenance}
                joblib.dump(head, child / 'head.joblib', compress=0)
                restored = joblib.load(child / 'head.joblib')
                with threadpool_limits(limits=config['cpu_threads']):
                    reloaded = probabilities(restored['classifier'], x_val, len(classes))
                np.testing.assert_allclose(reloaded, predicted, atol=1e-12, rtol=0)
                if not np.array_equal(reloaded.argmax(1), predicted.argmax(1)):
                    raise ValueError('Joblib round-trip labels differ')
                metrics['round_trip_max_probability_difference'] = float(np.abs(reloaded - predicted).max())
                current = pd.read_csv(child / 'val_predictions.csv', dtype={'id': str})
                metrics['paired_vs_frozen_control'] = paired_comparison(reference, current)
                write_json(child / 'metrics.json', metrics)
                row.update(status='completed', val_accuracy=metrics['val_accuracy'], val_examples=len(val))
                rows.append({'run_id': run_id, 'classifier': name, **{k: v for k, v in metrics.items() if not isinstance(v, (dict, list))}})
                candidates.append((metrics, order, child))
                print(metrics, flush=True)
            except Exception:
                (child / 'failure.txt').write_text(traceback.format_exc())
                rows.append({'run_id': run_id, 'classifier': name, 'status': 'failed'})
                print(f'{name} failed; see {child / "failure.txt"}', flush=True)
            finally:
                row['train_minutes'] = (time.perf_counter() - started) / 60
                append_result(row)
            pd.DataFrame(rows).to_csv(output / 'comparison.csv', index=False)
        if not candidates:
            raise ValueError('All classifiers failed')
        metrics, _, child = min(candidates, key=lambda item: (-item[0]['val_accuracy'], item[0]['val_log_loss'], item[1]))
        bundle = joblib.load(child / 'head.joblib')
        bundle['encoder_checkpoint'] = encoder
        joblib.dump(bundle, output / 'best_bundle.joblib', compress=0)
        write_json(output / 'selection.json', {'candidate': child.name, **metrics,
                                              'bundle_sha256': sha256(output / 'best_bundle.joblib')})
        print(f'Selected {child.name}: {metrics["val_accuracy"]:.6f}', flush=True)
    except Exception:
        (output / 'failure.txt').write_text(traceback.format_exc())
        row = result_row(args.run_id, args.owner, provenance, 'classifier_screen',
                         config['component']['checkpoint'], 'D-E020')
        row['train_minutes'] = (time.perf_counter() - started_suite) / 60
        append_result(row)
        raise


@torch.inference_mode()
def infer(bundle, records, image_root, device, batch_size, feature_output_path=None, crop_view=None):
    if feature_output_path is not None and crop_view is not None:
        raise ValueError('Fresh feature exports require the original center policy')
    if bundle['normalization'] not in ('per_image_l2', 'per_image_per_component_l2'):
        raise ValueError('Unsupported classifier feature normalization')
    multi = bundle['normalization'] == 'per_image_per_component_l2'
    checkpoints = bundle['encoder_checkpoints'] if multi else [bundle['encoder_checkpoint']]
    if not checkpoints or (multi and len(checkpoints) != len(bundle['component_dimensions'])):
        raise ValueError('Classifier component metadata is incomplete')
    blocks = []
    for checkpoint in checkpoints:
        if checkpoint['classes'] != bundle['classes'] or checkpoint['split_metadata'] != bundle['split_metadata']:
            raise ValueError('Classifier and encoder metadata differ')
        model, transform, _ = restore(checkpoint, device)
        transform = context_transform(transform, crop_view)
        dataset = SceneDataset(records, image_root, bundle['classes'], transform)
        features, _, ids = extract_features(model.encoder, DataLoader(dataset, batch_size=batch_size, num_workers=0),
                                            device, 'Classifier features')
        if ids != records['id'].tolist():
            raise ValueError('Classifier feature IDs/dimensions differ')
        blocks.append(features)
        del model
    if (sum(block.shape[1] for block in blocks) != bundle['feature_dimensions'] or
            multi and [block.shape[1] for block in blocks] != bundle['component_dimensions']):
        raise ValueError('Classifier feature IDs/dimensions differ')
    if feature_output_path is not None:
        specs = bundle['config'].get('components') or [bundle['config']['component']]
        if len(specs) != len(checkpoints) or feature_output_path.exists():
            raise ValueError('Fresh feature output or source metadata is invalid')
        torch.save({'blocks': blocks, 'ids': records.id.tolist(),
                    'targets': [bundle['classes'].index(label) for label in records.label],
                    'classes': bundle['classes'], 'split_metadata': bundle['split_metadata'],
                    'component_dimensions': [block.shape[1] for block in blocks],
                    'source_checkpoint_sha256': [bundle['input_sha256'][str(repo_path(spec['checkpoint']))]
                                                  for spec in specs]}, feature_output_path)
    values = normalized_features(blocks).double().numpy()
    with threadpool_limits(limits=2):
        predicted = probabilities(bundle['classifier'], values, len(bundle['classes']))
    return ids, predicted


def verify_prediction_reload(reference_path, actual_path, records, classes, bundle_path):
    _, _, arrays = load_prediction_arrays([reference_path, actual_path], records, classes)
    expected, actual = arrays
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
    if not np.array_equal(actual.argmax(1), expected.argmax(1)):
        raise ValueError('Reloaded classifier labels differ from cached predictions')
    return {'all_validation_labels_match': True, 'all_ids_targets_classes_match': True,
            'max_probability_difference': float(np.abs(actual-expected).max()),
            'bundle_sha256': sha256(bundle_path),
            'reference_predictions_sha256': sha256(reference_path),
            'fresh_predictions_sha256': sha256(actual_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    fitting = commands.add_parser('train')
    fitting.add_argument('--config', type=Path, default=ROOT / 'configs/classifier_screen.yaml')
    fitting.add_argument('--run-id', required=True)
    fitting.add_argument('--owner', required=True)
    for name in ['evaluate', 'predict']:
        command = commands.add_parser(name)
        command.add_argument('--checkpoint', type=Path, required=True)
        command.add_argument('--data-dir', type=Path, default=ROOT / 'data')
        command.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
        command.add_argument('--batch-size', type=int, default=8)
        command.add_argument('--cpu-threads', type=int, default=4)
        if name == 'evaluate':
            command.add_argument('--split-dir', type=Path, default=ROOT / 'splits')
            command.add_argument('--output-dir', type=Path, required=True)
            command.add_argument('--reference-predictions', type=Path)
        else:
            command.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'train':
        train(args)
        return
    if args.batch_size < 1 or args.cpu_threads < 1:
        parser.error('Batch size and CPU threads must be positive')
    torch.set_num_threads(args.cpu_threads)
    bundle = joblib.load(args.checkpoint)
    classes = bundle['classes']
    if args.command == 'evaluate':
        _, records, provided, metadata = load_training_records(args.data_dir, args.split_dir)
        if provided != classes or metadata != bundle['split_metadata']:
            raise ValueError('Classifier and shared validation differ')
        args.output_dir.mkdir(parents=True, exist_ok=False)
    else:
        if args.output.exists():
            raise ValueError('Submission output already exists')
        if pd.read_csv(args.data_dir / 'classes.csv')['label'].tolist() != classes:
            raise ValueError('Classifier and competition class order differ')
        records = pd.read_csv(args.data_dir / 'test.csv', dtype=str)[['id', 'file_path']]
        sample = pd.read_csv(args.data_dir / 'sample_submission.csv', dtype=str)
        if (list(sample.columns) != ['id', 'label'] or not records['id'].is_unique or
                not sample['id'].is_unique or set(records['id']) != set(sample['id'])):
            raise ValueError('Invalid test/sample IDs or schema')
    feature_output = (args.output_dir/'fresh_features.pt' if args.command == 'evaluate' and
                      bundle['normalization'] == 'per_image_per_component_l2' else None)
    ids, predicted = infer(bundle, records, args.data_dir / 'images', choose_device(args.device), args.batch_size,
                           feature_output_path=feature_output)
    if args.command == 'evaluate':
        targets = np.asarray([classes.index(label) for label in records['label']])
        metrics = save_validation(args.output_dir, ids, targets, predicted, classes)
        write_json(args.output_dir / 'evaluation.json', {**metrics, 'bundle_sha256': sha256(args.checkpoint)})
        if args.reference_predictions:
            verification = verify_prediction_reload(args.reference_predictions, args.output_dir/'val_predictions.csv',
                                                     records, classes, args.checkpoint)
            if feature_output is not None:
                verification['fresh_feature_cache_sha256'] = sha256(feature_output)
            write_json(args.output_dir/'verification.json', verification)
        print(metrics)
    else:
        labels = pd.Series([classes[i] for i in predicted.argmax(1)], index=ids)
        result = pd.DataFrame({'id': sample['id'], 'label': sample['id'].map(labels)})
        if result.isna().any().any():
            raise ValueError('Incomplete classifier predictions')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False)
        print(f'Saved {len(result)} predictions to {args.output}; nothing uploaded.')


if __name__ == '__main__':
    main()
