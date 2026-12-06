"""Test class-specific, shrunk voting weights on the seven member caches."""

import argparse
import json
import time
import traceback

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .common import load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .final_refit import check_hashes
from .finetune import reserve_run, result_row, snapshot_sources
from .member_pooling import BOUND, RUN_ID as MEMBER_ARCHIVE, average, base_weights
from .regularization import paired_comparison
from .seven_member_vote import read
from .train import append_result
from .uncertainty_vote import MEMBERS, RUN_ID as REFERENCE


RUN_ID = 'E069-classwise-shrinkage-v1'
PRUNE_RUN_ID = 'E074-one-member-pruning-v1'
PENALTIES = (0.001, 0.003, 0.01)
MINIMUM_GAIN = 3


def offsets(members, control, targets, penalty):
    count, _, classes = members.shape
    result = np.empty((count, classes), dtype=np.float64)
    for label in range(classes):
        matrix = members[:, :, label].T
        matrix = matrix-matrix.mean(1, keepdims=True)
        positives = targets == label
        weights = np.where(positives, 0.5/positives.sum(), 0.5/(~positives).sum())
        targets_residual = positives-control[:, label]
        normal = matrix.T @ (weights[:, None]*matrix)+penalty*np.eye(count)
        coefficients = np.linalg.solve(normal, matrix.T @ (weights*targets_residual))
        scale = max(1, np.abs(coefficients).max()/BOUND)
        result[:, label] = coefficients/scale
    np.testing.assert_allclose(result.sum(0), 0, atol=1e-10, rtol=0)
    return result


def predict(members, control, corrections):
    proposal = control+np.einsum('mrc,mc->rc', members, corrections, optimize=True)
    if (proposal < 0).any() or (proposal.sum(1) <= 0).any():
        raise ValueError('Classwise pooling returned invalid probabilities')
    return proposal/proposal.sum(1, keepdims=True)


def select(members, control, targets, fold_ids):
    before = control.argmax(1)
    folds = [fold_ids == index for index in np.unique(fold_ids)]
    candidates = []
    for penalty in PENALTIES:
        prediction = np.empty_like(targets)
        for heldout in folds:
            correction = offsets(members[:, ~heldout], control[~heldout], targets[~heldout], penalty)
            prediction[heldout] = predict(members[:, heldout], control[heldout], correction).argmax(1)
        delta = (prediction == targets).astype(int)-(before == targets)
        gains = [int(delta[rows].sum()) for rows in folds]
        candidates.append({'penalty': penalty, 'correct_gain': sum(gains), 'fold_gains': gains,
                           'positive_folds': sum(value > 0 for value in gains), 'changed': int((prediction != before).sum()),
                           'fixed': int((delta == 1).sum()), 'regressed': int((delta == -1).sum())})
    candidates.sort(key=lambda row: (-row['correct_gain'], row['changed'], -row['penalty']))
    selected = next((row for row in candidates if row['correct_gain'] >= MINIMUM_GAIN and row['positive_folds'] >= 2), None)
    return {'selected': selected, 'candidates': candidates}


def lock_classwise(output, members, control, targets, folds, _base_rule):
    selection = select(members, control, targets, folds)
    winner = selection['selected']
    if winner is None:
        return selection, None
    correction = offsets(members, control, targets, winner['penalty'])
    write_json(output/'class_offsets.json', correction.tolist())
    return selection, lambda scores, baseline: predict(scores, baseline, correction)


def evaluate(output, lock_rule=lock_classwise):
    prior = repo_path('outputs')/MEMBER_ARCHIVE
    base_dir = repo_path('outputs')/REFERENCE
    config = load_config(repo_path('configs/e047_final_refit.yaml'))
    fit, val, classes, _ = load_training_records(repo_path(config['data_directory']), repo_path(config['split_directory']))
    pinned = read(prior/'input_sha256.json')
    base = read(base_dir/'metrics.json')
    base_rule = read(base_dir/'selection.json')['selected']
    if base_rule is None or base_rule != base['selected'] or not base['gate_met']:
        raise ValueError('Missing the verified E062 control')
    fit_archive = prior/'member_fitting_probabilities.npz'
    with np.load(fit_archive, allow_pickle=False) as archive:
        members, targets, folds = (archive[name] for name in ('probabilities', 'targets', 'folds'))
        if (archive['ids'].tolist() != fit.id.tolist() or archive['classes'].tolist() != classes or
                targets.tolist() != [classes.index(label) for label in fit['label']]):
            raise ValueError('Cached fitting ID or class mismatch')
    control = base_weights(members, base_rule)[0]
    expected = [row['seven_correct']+gain for row, gain in zip(read(base_dir/'selection.json')['equal_fitting_folds'],
                                                            base_rule['fold_deltas'], strict=True)]
    if [int(((control.argmax(1) == targets) & (folds == index)).sum()) for index in np.unique(folds)] != expected:
        raise ValueError('Cached fitting control differs from E062')
    selection, rerank = lock_rule(output, members, control, targets, folds, base_rule)
    winner = selection['selected']
    write_json(output/'selection.json', selection)

    paths = [repo_path('outputs')/name/'val_predictions.csv' for _, name in MEMBERS] + [base_dir/'val_predictions.csv']
    ids, labels, (convnext, maxvit, control) = load_prediction_arrays(paths, val, classes)
    if base['correct'] != int((control.argmax(1) == labels).sum()):
        raise ValueError('Unexpected E062 control validation count')
    path = repo_path(config['source_manifest']).parent/'full-image-recheck/member_probabilities.npz'
    check_hashes({str(path): pinned[str(path)]})
    with np.load(path, allow_pickle=False) as archive:
        if archive['ids'].tolist() != ids or archive['classes'].tolist() != classes:
            raise ValueError('Cached member validation rows differ')
        members = np.concatenate([archive['probabilities'], np.stack([convnext, maxvit])])
    rebuilt = base_weights(members, base_rule)[0]
    np.testing.assert_allclose(rebuilt, control, rtol=0, atol=1e-7)
    np.testing.assert_array_equal(rebuilt.argmax(1), control.argmax(1))
    scores = rerank(members, control) if rerank is not None else control
    valid = save_validation(output, ids, labels, scores, classes)
    paired = paired_comparison(pd.read_csv(paths[-1], dtype={'id': str}), pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    gain = paired['net_correct']
    hashes = {**pinned, str(fit_archive): sha256(fit_archive)}
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    return {**valid, 'baseline_correct': base['correct'], 'selected': winner, 'correct_gain': gain,
            'paired': paired, 'gate_met': winner is not None and gain >= MINIMUM_GAIN}


def pruned_vote(members, base_rule, index):
    _, weights = base_weights(members, base_rule)
    old = weights[:, index].copy()
    weights[:, :6] += (old/5)[:, None]
    weights[:, index] = 0
    return average(members, weights)


def lock_pruning(_output, members, control, targets, folds, base_rule):
    reference = control.argmax(1)
    parts = [folds == fold for fold in np.unique(folds)]
    candidates = []
    for index in range(6):
        prediction = pruned_vote(members, base_rule, index).argmax(1)
        delta = (prediction == targets).astype(int)-(reference == targets)
        gains = [int(delta[part].sum()) for part in parts]
        candidates.append({'removed_member': index, 'correct_gain': sum(gains), 'fold_gains': gains,
                           'positive_folds': sum(gain > 0 for gain in gains), 'changed': int((prediction != reference).sum()),
                           'fixed': int((delta == 1).sum()), 'regressed': int((delta == -1).sum())})
    candidates.sort(key=lambda row: (-row['correct_gain'], row['changed'], row['removed_member']))
    winner = next((row for row in candidates if row['correct_gain'] >= MINIMUM_GAIN and row['positive_folds'] >= 2), None)
    selection = {'selected': winner, 'candidates': candidates}
    if winner is None:
        return selection, None
    return selection, lambda raw, _control: pruned_vote(raw, base_rule, winner['removed_member'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prune', action='store_true')
    args = parser.parse_args()
    run_id = PRUNE_RUN_ID if args.prune else RUN_ID
    architecture, decision = ('one_member_pruning', 'D-E074') if args.prune else ('classwise_shrinkage_pooling', 'D-E069')
    started = time.perf_counter()
    output, provenance = reserve_run(run_id)
    row = result_row(run_id, 'Codex', provenance, architecture, REFERENCE, decision)
    hypothesis = 'Removing a redundant voter helps E062' if args.prune else 'The seven members have consistent class-specific strengths'
    row.update(hypothesis=hypothesis, reference_run=REFERENCE)
    completion = {'status': 'failed'}
    try:
        snapshot_sources(output)
        settings = {'removals': list(range(6))} if args.prune else {'penalties': PENALTIES, 'offset_bound': BOUND}
        write_json(output/'config.json', {'reference': REFERENCE, 'member_archive': MEMBER_ARCHIVE,
                   **settings, 'minimum_gain': MINIMUM_GAIN})
        with threadpool_limits(limits=4):
            metrics = evaluate(output, lock_pruning if args.prune else lock_classwise)
        write_json(output/'metrics.json', metrics)
        row.update(status='completed', val_accuracy=metrics['val_accuracy'], val_examples=metrics['val_examples'])
        completion = {'status': 'completed', **metrics}
        print(json.dumps(completion), flush=True)
    except Exception:
        (output/'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        row['train_minutes'] = (time.perf_counter()-started)/60
        append_result(row)
        write_json(output/'completion.json', completion)


if __name__ == '__main__':
    main()
