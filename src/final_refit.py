"""Explicit final all-labeled refit; former holdout rows are training, never validation."""

import argparse
import copy
import gc
import json
from pathlib import Path
import time
import traceback
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .category_voting import checked_manifest, local_calibrated_clone
from .classifier_screen import probabilities
from .common import load_config, repo_path, sha256, write_json
from .dataset import SceneDataset, load_training_records
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import load_component, normalized_features
from .models import load_checkpoint
from .timm_models import restore
from .train import append_result, extract_features


SCOPE = 'final_all_labeled_training_no_independent_validation'


def check_hashes(hashes):
    changed = [path for path, digest in hashes.items() if sha256(repo_path(path)) != digest]
    if changed:
        raise ValueError(f'Protected input changed: {changed}')


def check_probabilities(values, rows, classes):
    values = np.asarray(values)
    if (values.shape != (rows, classes) or not np.isfinite(values).all() or
            (values < 0).any() or not np.allclose(values.sum(1), 1, rtol=0, atol=1e-5)):
        raise ValueError('Invalid probability dimensions/distributions')
    return values


def full_training(fit, val, classes, test_ids):
    records = pd.concat([fit, val], ignore_index=True)
    if (not records.id.is_unique or set(records.id) & set(test_ids) or
            set(records.label) != set(classes)):
        raise ValueError('Final fitting IDs/classes overlap or differ')
    targets = np.asarray([classes.index(label) for label in records.label])
    return records, targets


def fit_head(values, targets, training, epochs, seed):
    if epochs < 1 or len(values) != len(targets):
        raise ValueError('Invalid fixed head schedule or rows')
    head = nn.Linear(values.shape[1], int(max(targets)) + 1)
    # Match src.train: seed/reset the head after constructing the encoder/head.
    torch.manual_seed(seed)
    head.reset_parameters()
    optimizer = torch.optim.AdamW(head.parameters(), lr=training['learning_rate'],
                                 weight_decay=training['weight_decay'])
    loader = DataLoader(TensorDataset(values, torch.as_tensor(targets)),
                        batch_size=training['head_batch_size'], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    history = []
    for epoch in range(1, epochs + 1):
        total, seen = 0., 0
        for batch, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(head(batch), labels)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite final-fit head loss')
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(labels)
            seen += len(labels)
        history.append({'epoch': epoch, 'training_loss_online': total / seen,
                        'training_examples': seen})
    head.eval()
    return head, history


def fit_svm(bundle, values, targets, classes, metadata, seed):
    estimator = local_calibrated_clone(bundle, classes, metadata, values.shape[1], seed)
    captured = []
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        estimator.fit(normalized_features([values]).double().numpy(), targets)
    messages = [str(item.message) for item in captured]
    if any(issubclass(item.category, ConvergenceWarning) for item in captured):
        raise ValueError(f'Final SVM did not converge: {messages}')
    return estimator, messages


def feature_sample_check(checkpoint_path, values, records, classes, data, indices, batch):
    model, transform, _ = load_checkpoint(checkpoint_path, torch.device('cpu'))
    selected = records.iloc[indices].reset_index(drop=True)
    features, _, ids = extract_features(model.encoder, DataLoader(
        SceneDataset(selected, data / 'images', classes, transform),
        batch_size=batch, shuffle=False, num_workers=0), torch.device('cpu'), 'Checking cached images')
    if ids != selected.id.tolist():
        raise ValueError('Sampled feature image order differs')
    expected = values[indices]
    np.testing.assert_allclose(features.numpy(), expected.numpy(), rtol=1e-5, atol=1e-4)
    maximum = float((features - expected).abs().max())
    del model
    return maximum


def train_final(config, output, provenance):
    torch.set_num_threads(config['cpu_threads'])
    mp, ip = repo_path(config['source_manifest']), repo_path(config['source_inputs'])
    hashes = {str(mp): config['source_manifest_sha256'], str(ip): config['source_inputs_sha256'],
              str(repo_path(config['protected_submission'])): config['protected_submission_sha256']}
    check_hashes(hashes)
    manifest = checked_manifest(mp)
    specs = manifest['config']['members']
    if ([m['name'] for m in specs] != config['expected_members'] or
            [m['name'] for m in manifest['members']] != config['expected_members']):
        raise ValueError('Final-fit member order differs from frozen E047 recipe')
    original_hashes = json.loads(ip.read_text())
    check_hashes(original_hashes)
    hashes.update(original_hashes)
    data, split = repo_path(config['data_directory']), repo_path(config['split_directory'])
    fit, val, classes, metadata = load_training_records(data, split)
    if classes != manifest['classes'] or metadata != manifest['split_metadata']:
        raise ValueError('E047 classes/shared split differ')
    test = pd.read_csv(data / 'test.csv', dtype=str)
    if list(test.columns) != ['id', 'file_path'] or not test.id.is_unique:
        raise ValueError('Test data must contain only unique unlabeled records')
    records, targets = full_training(fit, val, classes, test.id)
    if len(records) != config['fitting_rows']:
        raise ValueError('Final fitting row count differs')
    for path in [data / name for name in ['train.csv', 'classes.csv', 'test.csv', 'sample_submission.csv']]:
        hashes[str(path)] = sha256(path)
    for path in split.iterdir():
        if path.is_file():
            hashes[str(path)] = sha256(path)
    write_json(output / 'fitting_membership.json', {'scope': SCOPE, 'ids': records.id.tolist(),
               'original_fit_rows': len(fit), 'former_validation_rows_now_training': len(val),
               'total_rows': len(records), 'test_rows_used_for_fitting': 0})
    write_json(output / 'input_sha256.json', hashes)
    results = []
    for spec, original in zip(specs, manifest['members']):
        name = spec['name']
        print(f'Refitting {name} on {len(records)} labeled images', flush=True)
        folder = output / name
        folder.mkdir()
        cp, blocks, sources = load_component(spec['component'], fit, val, classes, metadata)
        if any(original_hashes.get(path) != digest for path, digest in sources.items()):
            raise ValueError('Cached feature inputs differ from verified E047 inputs')
        source_path = repo_path(original['checkpoint'])
        hashes[str(source_path)] = original['checkpoint_sha256']
        check_hashes({str(source_path): original['checkpoint_sha256']})
        write_json(output / 'input_sha256.json', hashes)
        values = torch.cat(blocks, 0)
        indices = [0, len(fit) - 1, len(fit), len(records) - 1]
        difference = feature_sample_check(repo_path(spec['component']['checkpoint']), values,
                                         records, classes, data, indices, config['batch_size'])
        history, messages = [], []
        if original['backend'] == 'sklearn':
            bundle = joblib.load(source_path)
            estimator, messages = fit_svm(bundle, values, targets, classes, metadata, config['seed'])
            expected = probabilities(estimator, normalized_features([values]).double().numpy(), len(classes))
            updated = {**bundle, 'classifier': estimator, 'fit_scope': SCOPE,
                       'fitting_rows': len(records), 'final_fit_source_checkpoint_sha256': sha256(source_path),
                       'final_fit_calibration': 'StratifiedKFold(3, shuffle=True, random_state=42)',
                       'provenance': provenance}
            path = folder / 'classifier.joblib'
            joblib.dump(updated, path)
            restored = joblib.load(path)
            actual = probabilities(restored['classifier'], normalized_features([values]).double().numpy(), len(classes))
            del bundle, estimator, updated, restored
        else:
            epochs = config['head_epochs'][name]
            if epochs != cp['best_epoch'] or cp['config']['model'].get('freeze_encoder') is not True:
                raise ValueError('Final head schedule/frozen encoder differs from source selection')
            training = cp['config']['training']
            if training.get('optimizer') != 'AdamW' or training.get('loss') != 'cross_entropy':
                raise ValueError('Unsupported source head recipe')
            head, history = fit_head(values, targets, training, epochs, config['seed'])
            with torch.inference_mode():
                expected = head(values).softmax(1).numpy()
            updated = {**cp, 'state_dict': dict(cp['state_dict']), 'best_epoch': None,
                       'epochs_completed': epochs, 'fit_scope': SCOPE, 'fitting_rows': len(records),
                       'source_checkpoint_sha256': sha256(source_path), 'provenance': provenance,
                       'config': copy.deepcopy(cp['config'])}
            updated['config']['training'].update(epochs=epochs, selection_metric='none_final_fixed_epoch')
            for key, tensor in head.state_dict().items():
                updated['state_dict']['head.' + key] = tensor.detach().clone()
            if any(not torch.equal(tensor, updated['state_dict'][key]) for key, tensor in cp['state_dict'].items()
                   if not key.startswith('head.')):
                raise ValueError('Frozen encoder changed')
            path = folder / 'final.pt'
            torch.save(updated, path)
            restored = torch.load(path, map_location='cpu', weights_only=True)
            with torch.inference_mode():
                actual = nn.functional.linear(values, restored['state_dict']['head.weight'],
                                              restored['state_dict']['head.bias']).softmax(1).numpy()
            del head, updated, restored
        check_probabilities(actual, len(records), len(classes))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        if not np.array_equal(actual.argmax(1), expected.argmax(1)):
            raise ValueError('Final classifier reload labels differ')
        report = {'name': name, 'backend': original['backend'], 'checkpoint': str(path),
                  'checkpoint_sha256': sha256(path), 'scope': SCOPE, 'fitting_rows': len(records),
                  'sampled_actual_image_feature_max_difference': difference,
                  'serialization_max_probability_difference': float(np.abs(actual - expected).max()),
                  'training_history': history, 'warnings': messages}
        write_json(folder / 'report.json', report)
        results.append(report)
        write_json(output / 'progress.json', {'phase': 'fitting', 'completed_members': [x['name'] for x in results]})
        del cp, blocks, values, expected, actual
        gc.collect()
    check_hashes(hashes)
    write_json(output / 'input_sha256.json', hashes)
    final = {'scope': SCOPE, 'rule': 'equal_mean_probabilities', 'classes': classes,
             'split_metadata': metadata, 'fitting_rows': len(records), 'members': results,
             'source_manifest_sha256': config['source_manifest_sha256'], 'config': config}
    write_json(output / 'manifest.json', final)
    write_json(output / 'verification.json', {'scope': SCOPE, 'all_members_refitted': True,
               'sampled_image_feature_checks_passed': True, 'all_classifier_reloads_match': True,
               'source_inputs_and_S005_unchanged': True, 'independent_validation_accuracy': None,
               'manifest_sha256': sha256(output / 'manifest.json')})
    return {'members': len(results), 'fitting_rows': len(records), 'scope': SCOPE}


def predict_final(run_dir, output, csv_path, reuse_dir=None):
    manifest = json.loads((run_dir / 'manifest.json').read_text())
    proof = json.loads((run_dir / 'verification.json').read_text())
    if (manifest['scope'] != SCOPE or manifest['rule'] != 'equal_mean_probabilities' or
            not proof['all_classifier_reloads_match'] or
            proof['manifest_sha256'] != sha256(run_dir / 'manifest.json') or csv_path.exists()):
        raise ValueError('Final-fit manifest/proof/output differs')
    check_hashes(json.loads((run_dir / 'input_sha256.json').read_text()))
    config, classes = manifest['config'], manifest['classes']
    torch.set_num_threads(config['cpu_threads'])
    data = repo_path(config['data_directory'])
    records, sample = pd.read_csv(data / 'test.csv', dtype=str), pd.read_csv(data / 'sample_submission.csv', dtype=str)
    if (list(records.columns) != ['id', 'file_path'] or list(sample.columns) != ['id', 'label'] or
            not records.id.is_unique or not sample.id.is_unique or set(records.id) != set(sample.id) or
            pd.read_csv(data / 'classes.csv').label.tolist() != classes):
        raise ValueError('Final submission IDs/classes/schema differ')
    fitting_ids = set(json.loads((run_dir / 'fitting_membership.json').read_text())['ids'])
    if set(records.id) & fitting_ids:
        raise ValueError('Prediction rows overlap labeled fitting data')
    inputs = {str(run_dir / name): sha256(run_dir / name) for name in
              ['manifest.json', 'verification.json', 'input_sha256.json', 'fitting_membership.json']}
    if reuse_dir is not None:
        prior = json.loads((reuse_dir / 'config.json').read_text())
        if Path(prior['run_dir']).resolve() != run_dir.resolve():
            raise ValueError('Recovery feature cache belongs to a different final-fit run')
        inputs[str(reuse_dir / 'config.json')] = sha256(reuse_dir / 'config.json')
    for name in ['test.csv', 'sample_submission.csv', 'classes.csv']:
        inputs[str(data / name)] = sha256(data / name)
    for file in records.file_path:
        path = data / 'images' / file
        if not path.resolve().is_relative_to((data / 'images').resolve()):
            raise ValueError('Test image path escapes image root')
        inputs[str(path)] = sha256(path)
    arrays = []
    for member in manifest['members']:
        print('Predicting final-fit member ' + member['name'], flush=True)
        path = Path(member['checkpoint'])
        inputs[str(path)] = member['checkpoint_sha256']
        check_hashes({str(path): member['checkpoint_sha256']})
        folder = output / member['name']
        folder.mkdir()
        bundle = None
        if member['backend'] == 'sklearn':
            bundle = joblib.load(path)
            model, transform, cp = restore(bundle['encoder_checkpoint'], torch.device('cpu'))
        else:
            model, transform, cp = load_checkpoint(path, torch.device('cpu'))
        if cp['classes'] != classes or cp['split_metadata'] != manifest['split_metadata']:
            raise ValueError('Final encoder classes/provenance differ')
        dataset = SceneDataset(records, data / 'images', classes, transform)
        cached = reuse_dir / member['name'] / 'test_features.pt' if reuse_dir is not None else None
        if cached is not None and cached.exists():
            inputs[str(cached)] = sha256(cached)
            saved = torch.load(cached, map_location='cpu', weights_only=True)
            if (saved['ids'] != records.id.tolist() or saved['classes'] != classes or
                    saved['member_checkpoint_sha256'] != member['checkpoint_sha256'] or
                    saved['features'].ndim != 2 or len(saved['features']) != len(records) or
                    not torch.isfinite(saved['features']).all()):
                raise ValueError('Recovery feature cache metadata/content differs')
            indices = np.unique(np.linspace(0, len(records)-1, min(8, len(records)), dtype=int))
            subset = records.iloc[indices].reset_index(drop=True)
            fresh, _, checked_ids = extract_features(model.encoder, DataLoader(
                SceneDataset(subset, data/'images', classes, transform), batch_size=config['batch_size'],
                shuffle=False, num_workers=0), torch.device('cpu'), 'Checking recovered test features')
            if checked_ids != subset.id.tolist():
                raise ValueError('Recovery sample IDs differ')
            np.testing.assert_allclose(fresh.numpy(), saved['features'][indices].numpy(), rtol=1e-5, atol=1e-4)
            features, ids = saved['features'], saved['ids']
            targets = torch.full((len(ids),), -1)
            write_json(folder/'recovery.json', {'source': str(cached), 'sha256': inputs[str(cached)],
                       'sampled_fresh_images': len(indices), 'sampled_max_feature_difference':
                       float((fresh-saved['features'][indices]).abs().max())})
            del saved, fresh
        else:
            features, targets, ids = extract_features(model.encoder, DataLoader(dataset, batch_size=config['batch_size'],
                                                     shuffle=False, num_workers=0), torch.device('cpu'), 'Test features')
        if ids != records.id.tolist() or not (targets == -1).all():
            raise ValueError('Test feature IDs or unlabeled targets differ')
        torch.save({'features': features, 'ids': ids, 'classes': classes,
                    'member_checkpoint_sha256': member['checkpoint_sha256']}, folder / 'test_features.pt')
        if bundle is not None:
            values = normalized_features([features]).double().numpy()
            predicted = probabilities(bundle['classifier'], values, len(classes))
            reloaded = probabilities(joblib.load(path)['classifier'], values, len(classes))
        else:
            with torch.inference_mode():
                predicted = model.head(features).softmax(1).numpy()
                state = torch.load(path, map_location='cpu', weights_only=True)['state_dict']
                reloaded = nn.functional.linear(features, state['head.weight'], state['head.bias']).softmax(1).numpy()
        check_probabilities(predicted, len(records), len(classes))
        np.testing.assert_allclose(reloaded, predicted, rtol=0, atol=1e-12)
        if not np.array_equal(reloaded.argmax(1), predicted.argmax(1)):
            raise ValueError('Test saved-classifier labels differ')
        np.save(folder / 'probabilities.npy', predicted)
        arrays.append(predicted)
        write_json(output / 'progress.json', {'phase': 'prediction', 'completed_members': len(arrays)})
        del model, cp, features, bundle, dataset, predicted, reloaded
        gc.collect()
    scores = check_probabilities(np.mean(arrays, 0), len(records), len(classes))
    np.savez_compressed(output / 'member_probabilities.npz', probabilities=np.asarray(arrays),
                        ids=np.asarray(records.id), classes=np.asarray(classes))
    check_hashes(inputs)
    check_hashes(json.loads((run_dir / 'input_sha256.json').read_text()))
    labels = pd.Series([classes[i] for i in scores.argmax(1)], index=records.id)
    result = pd.DataFrame({'id': sample.id, 'label': sample.id.map(labels)})
    if result.isna().any().any() or not result.label.isin(classes).all():
        raise ValueError('Incomplete final submission labels')
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(csv_path, index=False, mode='x')
    reread = pd.read_csv(csv_path, dtype=str)
    if not reread.equals(result.reset_index(drop=True)):
        raise ValueError('CSV serialization/order differs')
    write_json(output / 'input_sha256.json', inputs)
    report = {'scope': SCOPE, 'csv': str(csv_path), 'rows': len(result), 'csv_sha256': sha256(csv_path),
              'sample_order_and_schema_match': True, 'all_labels_valid': True,
              'all_member_serializations_match': True, 'source_and_S005_unchanged': True,
              'independent_validation_accuracy': None, 'test_accuracy': None, 'uploaded': False,
              'member_probabilities_sha256': sha256(output / 'member_probabilities.npz')}
    write_json(output / 'verification.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['train', 'predict'])
    parser.add_argument('--config', type=Path, default=Path('configs/e047_final_refit.yaml'))
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--reuse-test-features', type=Path)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--owner', required=True)
    args = parser.parse_args()
    if args.command == 'predict' and (not args.run_dir or not args.output):
        parser.error('predict requires --run-dir and --output')
    config = load_config(args.config)
    output, provenance = reserve_run(args.run_id)
    snapshot_sources(output)
    write_json(output / 'config.json', {**config, 'command': args.command,
               'run_dir': str(args.run_dir), 'submission_output': str(args.output),
               'reuse_test_features': str(args.reuse_test_features)})
    row = result_row(args.run_id, args.owner, provenance, 'E047_full_labeled_' + args.command,
                     config['source_manifest'], config['decision_id'])
    row.update(hypothesis='Refit fixed E047 classifiers using all labeled rows; no heldout score',
               reference_run='E047-five-model-category-v1-equal')
    started = time.perf_counter()
    try:
        with threadpool_limits(limits=config['cpu_threads']):
            report = (train_final(config, output, provenance) if args.command == 'train' else
                      predict_final(args.run_dir, output, args.output, args.reuse_test_features))
        row['status'] = 'completed'
        write_json(output / 'status.json', {'phase': 'completed', 'wall_minutes': (time.perf_counter()-started)/60})
        print(report, flush=True)
    except Exception:
        (output / 'failure.txt').write_text(traceback.format_exc())
        write_json(output / 'status.json', {'phase': 'failed'})
        raise
    finally:
        row['train_minutes'] = (time.perf_counter()-started)/60
        append_result(row)


if __name__ == '__main__':
    main()
