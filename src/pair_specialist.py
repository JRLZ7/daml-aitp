"""Evaluate a fixed two-class specialist with E047 top-two routing."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import time
import traceback

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch

from .category_voting import checked_manifest
from .common import load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .final_refit import check_hashes
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import load_component, normalized_features
from .regularization import paired_comparison
from .train import append_result


def fit_specialist(features, targets, pair, config):
    subset = np.isin(targets, pair)
    model = LogisticRegression(C=config['C'], solver='lbfgs', max_iter=1000,
                               random_state=config['seed'])
    model.fit(features[subset], targets[subset])
    if set(model.classes_) != set(pair) or model.n_iter_.max() >= model.max_iter:
        raise ValueError('Specialist class or convergence check failed')
    return model


def apply_specialist(model, features, base, pair):
    top_two = np.argsort(-base, axis=1, kind='stable')[:, :2]
    routed = (np.sort(top_two, axis=1) == sorted(pair)).all(1)
    candidates = np.flatnonzero(routed)
    updated = base.copy()
    if len(candidates):
        choices = model.predict(features[candidates])
        changed = candidates[choices != top_two[candidates, 0]]
        first, second = top_two[changed].T
        updated[changed, first] = base[changed, second]
        updated[changed, second] = base[changed, first]
        if not np.array_equal(updated.argmax(1)[candidates], choices):
            raise ValueError('Specialist score swap did not reproduce its decisions')
    return updated, routed


def routed_report(before, after, targets, routed, pair):
    old, new = before.argmax(1), after.argmax(1)
    correct_before, correct_after = old == targets, new == targets
    changed = old != new
    if (changed & ~routed).any():
        raise ValueError('Predictions changed outside the route')
    fixed = int((~correct_before & correct_after).sum())
    broken = int((correct_before & ~correct_after).sum())
    outside = ~np.isin(targets, pair)
    return {'examples': len(targets), 'routed': int(routed.sum()), 'changed': int(changed.sum()),
            'routed_other_true_class': int((routed & outside).sum()),
            'changed_other_true_class': int((changed & outside).sum()),
            'correct_before': int(correct_before.sum()), 'correct_after': int(correct_after.sum()),
            'corrected': fixed, 'regressed': broken, 'net': fixed-broken}


def run(config, output):
    torch.set_num_threads(config['cpu_threads'])
    reference = load_config(repo_path(config['reference_config']))
    source = load_config(repo_path(reference['source_config']))
    manifest_path = repo_path(source['source_manifest'])
    provenance_path = repo_path(source['source_inputs'])
    hashes = {str(manifest_path): source['source_manifest_sha256'],
              str(provenance_path): source['source_inputs_sha256'],
              source['protected_submission']: source['protected_submission_sha256'],
              'submissions/final/E047_fullfit_S007.csv': reference['protected_s007_sha256']}
    check_hashes(hashes)
    expected_features = json.loads(provenance_path.read_text())
    check_hashes(expected_features)
    hashes.update(expected_features)
    manifest = checked_manifest(manifest_path)
    fit, val, classes, metadata = load_training_records(repo_path(source['data_directory']),
                                                         repo_path(source['split_directory']))
    specs = manifest['config']['members']
    names = [member['name'] for member in specs]
    if (classes != manifest['classes'] or metadata != manifest['split_metadata'] or
            names != source['expected_members']):
        raise ValueError('E047 classes, split or member order differs')
    pair = [classes.index(label) for label in config['pair']]
    train_blocks, validation_blocks = [], []
    for spec in specs:
        _, blocks, inputs = load_component(spec['component'], fit, val, classes, metadata)
        if any(hashes.get(path) != digest for path, digest in inputs.items()):
            raise ValueError('Cached features differ from E047')
        train_blocks.append(blocks[0])
        validation_blocks.append(blocks[1])
    scale = (sum(block.shape[1] for block in train_blocks)/len(train_blocks))**.5
    x = (normalized_features(train_blocks)*scale).double().numpy()
    xv = (normalized_features(validation_blocks)*scale).double().numpy()
    paths = [manifest_path.parent/f'{name}_fitting_oof_predictions.csv' for name in names]
    fold_path = manifest_path.parent/'fitting_oof_folds.json'
    new_hashes = {str(path): sha256(path) for path in [*paths, fold_path]}
    # Reuse the exact files consumed by the original error audit.
    audited = json.loads(repo_path('experiments/metrics/A001-e047-error-audit/audit.json').read_text())
    audit_hashes = {Path(path).name: digest for path, digest in audited['inputs_sha256'].items()}
    if any(audit_hashes[Path(path).name] != digest for path, digest in new_hashes.items()):
        raise ValueError('Fitting fold or probability artifacts differ from the audit')
    hashes.update(new_hashes)
    ids, y, arrays = load_prediction_arrays(paths, fit, classes)
    base = np.mean(arrays, axis=0)
    updated, routed = base.copy(), np.zeros(len(y), dtype=bool)
    coverage = np.zeros(len(y), dtype=int)
    reports = []
    for fold in json.loads(fold_path.read_text()):
        train, held = set(fold['fitting_ids']), set(fold['heldout_ids'])
        if train & held or train | held != set(ids):
            raise ValueError('Invalid fitting fold partition')
        train_mask, hold_mask = np.isin(ids, list(train)), np.isin(ids, list(held))
        model = fit_specialist(x[train_mask], y[train_mask], pair, config)
        updated[hold_mask], routed[hold_mask] = apply_specialist(model, x[hold_mask], base[hold_mask], pair)
        coverage[hold_mask] += 1
        reports.append({'fold': fold['fold'], 'pair_training_rows': int(np.isin(y[train_mask], pair).sum()),
                        **routed_report(base[hold_mask], updated[hold_mask], y[hold_mask], routed[hold_mask], pair)})
    if not (coverage == 1).all():
        raise ValueError('Incomplete fitting fold coverage')
    fitting = routed_report(base, updated, y, routed, pair)
    model = fit_specialist(x, y, pair, config)
    checkpoint = output/'specialist.joblib'
    joblib.dump({'classifier': model, 'pair': config['pair'], 'classes': classes,
                 'scale': scale, 'components': specs, 'source_hashes': hashes}, checkpoint)
    path = repo_path(reference['reference_predictions'])
    hashes[str(path)] = reference['reference_sha256']
    check_hashes(hashes)
    val_ids, val_y, arrays = load_prediction_arrays([path], val, classes)
    before = arrays[0]
    if (before.argmax(1) == val_y).sum() != 968:
        raise ValueError('E047 validation control differs')
    after, routed = apply_specialist(model, xv, before, pair)
    np.testing.assert_array_equal(after, apply_specialist(joblib.load(checkpoint)['classifier'], xv, before, pair)[0])
    validation = routed_report(before, after, val_y, routed, pair)
    metrics = save_validation(output, val_ids, val_y, after, classes)
    candidate = pd.read_csv(output/'val_predictions.csv', dtype={'id': str})
    original = pd.read_csv(path, dtype={'id': str})
    details = candidate[['id', 'true_label', 'pred_label']].copy()
    details.insert(2, 'e047_label', [classes[i] for i in before.argmax(1)])
    details[routed].to_csv(output/'routed_validation.csv', index=False)
    result = {'pair': config['pair'], 'fitting_oof': fitting, 'folds': reports,
              'pair_training_rows': int(np.isin(y, pair).sum()), 'validation': validation,
              'paired_vs_e047': paired_comparison(original, candidate),
              'checkpoint_sha256': sha256(checkpoint), 'reload_exact': True, **metrics}
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    write_json(output/'metrics.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--owner', required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    output, provenance = reserve_run(args.run_id)
    row = result_row(args.run_id, args.owner, provenance, 'top_two_logistic_specialist',
                     'E047-pinned-five-feature-caches', 'D-E050')
    row.update(hypothesis='Bookstore/library specialist improves E047 when this pair leads the vote',
               reference_run='E047-five-model-category-v1-equal')
    started = time.perf_counter()
    completion = {'status': 'failed'}
    try:
        snapshot_sources(output)
        write_json(output/'config.json', config)
        write_json(output/'environment.json', {name: version(name) for name in ['torch', 'numpy', 'scikit-learn', 'pandas']})
        with threadpool_limits(limits=config['cpu_threads']):
            metrics = run(config, output)
        row.update(status='completed', val_accuracy=metrics['val_accuracy'], val_examples=metrics['val_examples'])
        completion = {'status': 'completed', 'fitting_oof': metrics['fitting_oof'], 'validation': metrics['validation']}
    except Exception:
        (output/'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        row['train_minutes'] = (time.perf_counter()-started)/60
        try:
            append_result(row)
        except Exception:
            completion = {'status': 'failed', 'reason': 'Could not record experiment'}
            raise
        finally:
            write_json(output/'completion.json', completion)
            print(json.dumps(completion), flush=True)
