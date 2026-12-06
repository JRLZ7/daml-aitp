"""Evaluate restrained weight learning and power means on E062's seven voters."""

import json
import time
import traceback

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
import torch

from .category_voting import checked_manifest
from .common import load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .final_refit import check_hashes
from .finetune import reserve_run, result_row, snapshot_sources
from .regularization import paired_comparison
from .seven_member_vote import compare, read
from .train import append_result
from .uncertainty_vote import MEMBERS, RUN_ID as REFERENCE, combine


RUN_ID = 'E066-seven-member-pooling-v1'
RECIPES = tuple({'penalty': penalty} for penalty in (1, 5, 20)) + tuple(
    {'power': power, 'blend': blend} for power in (0.5, 2.0) for blend in (0.20, 0.35))
BOUND = 0.05
MINIMUM_GAIN = 3


def average(members, weights):
    return np.einsum('mrc,rm->rc', members, weights, optimize=True)


def base_weights(members, control_rule):
    six = members[:6].mean(0)
    control, active = combine(six, members[6], control_rule)
    maxvit = np.where(active, control_rule['weight'], 1/7)
    weights = np.repeat(((1-maxvit)/6)[:, None], 7, axis=1)
    weights[:, -1] = maxvit
    return control, weights


def fit_offsets(members, weights, targets, penalty):
    correct = members[:, np.arange(len(targets)), targets].T
    baseline = np.einsum('rm,rm->r', correct, weights)

    def objective(delta):
        values = np.maximum(baseline + correct @ delta, 1e-15)
        cost = -np.log(values).mean() + 0.5*penalty*(delta @ delta)
        gradient = -(correct / values[:, None]).mean(0) + penalty*delta
        return cost, gradient

    result = minimize(objective, np.zeros(7), method='SLSQP', jac=True, bounds=[(-BOUND, BOUND)]*7,
                      constraints={'type': 'eq', 'fun': np.sum, 'jac': lambda _: np.ones(7)},
                      options={'ftol': 1e-11, 'maxiter': 100})
    if not result.success or not np.isclose(result.x.sum(), 0., atol=1e-10):
        raise ValueError(f'Constrained ensemble fit failed: {result.message}')
    return result.x


def predict(members, weights, control, rule):
    if 'offsets' in rule:
        return average(members, weights+rule['offsets'])
    power, blend = rule['power'], rule['blend']
    scores = average(members**power, weights)**(1/power)
    return (1-blend)*control + blend*(scores/scores.sum(1, keepdims=True))


def select(members, weights, control, targets, fold_ids):
    baseline = control.argmax(1) == targets
    folds = [fold_ids == index for index in np.unique(fold_ids)]
    candidates = []
    for index, recipe in enumerate(RECIPES):
        predictions = np.empty_like(targets)
        for heldout in folds:
            rule = recipe.copy()
            if 'penalty' in recipe:
                rule['offsets'] = fit_offsets(members[:, ~heldout], weights[~heldout], targets[~heldout], recipe['penalty'])
            predictions[heldout] = predict(members[:, heldout], weights[heldout], control[heldout], rule).argmax(1)
        delta = (predictions == targets).astype(int)-baseline
        gains = [int(delta[heldout].sum()) for heldout in folds]
        candidates.append({**recipe, 'index': index, 'correct_gain': sum(gains), 'fold_gains': gains,
                           'positive_folds': sum(gain > 0 for gain in gains),
                           'changed': int((predictions != control.argmax(1)).sum()),
                           'fixed': int((delta == 1).sum()), 'regressed': int((delta == -1).sum())})
    candidates.sort(key=lambda entry: (-entry['correct_gain'], entry['changed'], entry['index']))
    winner = next((entry for entry in candidates if entry['correct_gain'] > 0 and entry['positive_folds'] >= 2), None)
    if winner is not None and 'penalty' in winner:
        winner = {**winner, 'offsets': fit_offsets(members, weights, targets, winner['penalty']).tolist()}
    return {'selected': winner, 'candidates': candidates}


def evaluate(output):
    reference = repo_path('outputs')/REFERENCE
    base = read(reference/'metrics.json')
    rule = read(reference/'selection.json')['selected']
    if rule is None or rule != base['selected'] or not base['gate_met']:
        raise ValueError('Missing the verified E062 control')
    config = load_config(repo_path('configs/e047_final_refit.yaml'))
    fit, val, classes, _ = load_training_records(repo_path(config['data_directory']), repo_path(config['split_directory']))
    manifest_path = repo_path(config['source_manifest'])
    manifest = checked_manifest(manifest_path)
    fitting_files = [manifest_path.parent/f"{member['name']}_fitting_oof_predictions.csv" for member in manifest['members']]
    verified = read(repo_path('outputs/E053-large-six-member-equal-v1/input_sha256.json'))
    check_hashes({str(path): verified[str(path)] for path in fitting_files})
    ids, _, first_five = load_prediction_arrays(fitting_files, fit, classes)
    member_fit = np.empty((7, len(ids), len(classes)), dtype=np.float64)
    member_fit[:5] = first_five

    def remember(heldout, _models, center, _six):
        member_fit[5:, heldout] = center

    def lock(six, extra, targets, fold_ids, counts, _features):
        control, weights = base_weights(member_fit, rule)
        np.testing.assert_allclose(control, combine(six, extra, rule)[0], atol=1e-12, rtol=0)
        expected = [row['seven_correct']+gain for row, gain in zip(counts, rule['fold_deltas'], strict=True)]
        got = [int(((control.argmax(1) == targets) & (fold_ids == row['fold'])).sum()) for row in counts]
        if expected != got:
            raise ValueError('Fitting counts differ from E062')
        np.savez_compressed(output/'member_fitting_probabilities.npz', probabilities=member_fit,
                            targets=targets, folds=fold_ids, ids=np.asarray(ids, dtype=str), classes=np.asarray(classes, dtype=str))
        write_json(output/'selection.json', select(member_fit, weights, control, targets, fold_ids))

    parity = output/'equal_vote_recheck'
    parity.mkdir()
    compare(parity, MEMBERS, fitting_selector=lock, fold_observer=remember)
    selected = read(output/'selection.json')['selected']
    paths = [repo_path('outputs')/member/'val_predictions.csv' for _, member in MEMBERS] + [reference/'val_predictions.csv']
    ids, targets, (convnext, maxvit, control) = load_prediction_arrays(paths, val, classes)
    image_archive = manifest_path.parent/'full-image-recheck/member_probabilities.npz'
    pinned = read(parity/'input_sha256.json')
    check_hashes({str(image_archive): pinned[str(image_archive)]})
    with np.load(image_archive, allow_pickle=False) as archive:
        if archive['ids'].tolist() != ids or archive['classes'].tolist() != classes:
            raise ValueError('Verified validation member arrays are in a different order')
        members = np.concatenate([archive['probabilities'], np.stack([convnext, maxvit])])
    recomputed, weights = base_weights(members, rule)
    np.testing.assert_allclose(recomputed, control, rtol=0, atol=1e-7)
    np.testing.assert_array_equal(recomputed.argmax(1), control.argmax(1))
    candidate = predict(members, weights, control, selected) if selected is not None else control
    metrics = save_validation(output, ids, targets, candidate, classes)
    paired = paired_comparison(pd.read_csv(paths[-1], dtype={'id': str}),
                               pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    gain = metrics['correct']-base['correct']
    if gain != paired['net_correct']:
        raise ValueError('Validation control differs from E062')
    hashes = {**pinned, **{str(path): sha256(path) for path in [*paths, reference/'selection.json', reference/'metrics.json']}}
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    return {**metrics, 'selected': selected, 'baseline_correct': base['correct'], 'correct_gain': gain,
            'paired': paired, 'gate_met': selected is not None and gain >= MINIMUM_GAIN}


def main():
    started = time.perf_counter()
    output, provenance = reserve_run(RUN_ID)
    row = result_row(RUN_ID, 'Codex', provenance, 'regularized_member_pooling', REFERENCE, 'D-E066')
    row.update(hypothesis='Small constituent vote changes improve E062', reference_run=REFERENCE)
    completion = {'status': 'failed'}
    try:
        torch.set_num_threads(4)
        snapshot_sources(output)
        write_json(output/'config.json', {'reference': REFERENCE, 'recipes': RECIPES, 'offset_bound': BOUND,
                   'minimum_validation_gain': MINIMUM_GAIN})
        with threadpool_limits(limits=4):
            metrics = evaluate(output)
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
