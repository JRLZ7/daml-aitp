"""Test fixed alternative C values for the two strongest frozen-feature voters."""

import json
import time
import traceback

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from .classifier_screen import probabilities
from .common import load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .final_refit import check_hashes, fit_svm
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import load_component, normalized_features
from .member_pooling import RUN_ID as ARCHIVE_RUN, base_weights
from .regularization import paired_comparison
from .selective_flip import gap
from .seven_member_vote import read
from .train import append_result
from .uncertainty_vote import MEMBERS, RUN_ID as CONTROL
from .venue_specialist import LABELS, PAIR_RUN_ID as REFERENCE, route


RUN_ID = 'E094-large-svm-regularization-v1'
CANDIDATES = (0.25, 4.0)
FITTING_GAIN = 3
VALIDATION_GAIN = 2


def with_regularization(bundle, regularization):
    classifier = clone(bundle['classifier']).set_params(estimator__svm__C=regularization)
    return {**bundle, 'classifier': classifier}


def observe(control, replacement, prior_member, weights, allowed):
    scores = control.copy()
    scores[allowed] += weights[allowed, None]*(replacement[allowed]-prior_member[allowed])
    return scores


def evaluate(output):
    cfg = load_config(repo_path('configs/e047_final_refit.yaml'))
    fit, val, classes, metadata = load_training_records(repo_path(cfg['data_directory']), repo_path(cfg['split_directory']))
    venues = np.asarray([classes.index(label) for label in LABELS])
    root = repo_path('outputs')
    anchor = root/CONTROL/'selection.json'
    prior = read(anchor)
    archive_path = root/ARCHIVE_RUN/'member_fitting_probabilities.npz'
    with np.load(archive_path, allow_pickle=False) as archive:
        ids, targets, folds, members = (archive[name] for name in ('ids', 'targets', 'folds', 'probabilities'))
        if (ids.tolist() != fit.id.tolist() or archive['classes'].tolist() != classes or
                targets.tolist() != [classes.index(label) for label in fit.label]):
            raise ValueError('The fitting archive differs from the committed split')
    control, weights = base_weights(members, prior['selected'])
    original = control.argmax(1)
    eligible = ~route(control, venues, None)
    held = [folds == fold for fold in np.unique(folds)]
    expected = [item['seven_correct']+gain for item, gain in zip(prior['equal_fitting_folds'],
                                                               prior['selected']['fold_deltas'], strict=True)]
    if [int(((original == targets) & rows).sum()) for rows in held] != expected:
        raise ValueError('The cached fitting baseline differs from E062')
    hashes, trials, candidates, models = {}, [], [], []
    for offset, (config_path, experiment_id) in enumerate(MEMBERS, start=5):
        config = load_config(repo_path(config_path))
        folder = root/experiment_id
        bundle_path = folder/'best_bundle.joblib'
        hashes[str(bundle_path)] = read(folder/'metrics.json')['bundle_sha256']
        check_hashes({str(bundle_path): hashes[str(bundle_path)]})
        bundle = joblib.load(bundle_path)
        _, (training, validation), input_hashes = load_component(config['component'], fit, val, classes, metadata)
        if any(bundle['input_sha256'].get(path) != digest for path, digest in input_hashes.items()):
            raise ValueError('Candidate frozen features differ from the original SVM')
        hashes.update(input_hashes)
        fold_path = folder/'fitting_cv_folds.json'
        for entry in read(fold_path):
            rows = folds == entry['fold']
            if set(ids[rows]) != set(entry['heldout_ids']) or set(ids[~rows]) != set(entry['fitting_ids']):
                raise ValueError('Candidate fold IDs differ from the cached baseline')
        hashes[str(fold_path)] = sha256(fold_path)
        models.append((bundle, training, validation, config['seed']))
        for regularization in CANDIDATES:
            variant = with_regularization(bundle, regularization)
            replacement = np.empty_like(control)
            for rows in held:
                estimator, _ = fit_svm(variant, training[~rows], targets[~rows], classes, metadata, config['seed'])
                replacement[rows] = probabilities(estimator, normalized_features([training[rows]]).double().numpy(), len(classes))
            scores = observe(control, replacement, members[offset], weights[:, offset], eligible)
            prediction = scores.argmax(1)
            delta = (prediction == targets).astype(int)-(original == targets)
            gains = [int(delta[rows].sum()) for rows in held]
            trial = {'member_index': offset, 'source': experiment_id, 'C': regularization, 'order': len(candidates),
                     'correct_gain': sum(gains), 'fold_gains': gains, 'positive_folds': sum(gain > 0 for gain in gains),
                     'changed': int((prediction != original).sum()), 'fixed': int((delta == 1).sum()),
                     'regressed': int((delta == -1).sum())}
            print(json.dumps(trial), flush=True)
            trials.append(replacement)
            candidates.append(trial)
    candidates.sort(key=lambda row: (-row['correct_gain'], row['changed'], row['order']))
    selected = next((row for row in candidates if row['correct_gain'] >= FITTING_GAIN and row['positive_folds'] >= 2), None)
    write_json(output/'selection.json', {'selected': selected, 'candidates': candidates})
    np.savez_compressed(output/'fitting_alternatives.npz', ids=ids, probabilities=np.stack(trials), folds=folds)

    paths = [root/run/'val_predictions.csv' for run in (CONTROL, REFERENCE, 'E053-large-six-member-equal-v1',
                                                      MEMBERS[0][1], MEMBERS[1][1])]
    ids, val_targets, (control, retained, six, large, maxvit) = load_prediction_arrays(paths, val, classes)
    baseline_correct = read(root/REFERENCE/'metrics.json')['correct']
    if int((retained.argmax(1) == val_targets).sum()) != baseline_correct:
        raise ValueError('Validation baseline differs from E077')
    candidate = retained
    if selected is not None:
        slot = selected['member_index']-5
        bundle, training, validation, seed = models[slot]
        estimator, _ = fit_svm(with_regularization(bundle, selected['C']), training, targets, classes, metadata, seed)
        novel = probabilities(estimator, normalized_features([validation]).double().numpy(), len(classes))
        max_weight = np.where(gap(six) <= prior['selected']['margin'], prior['selected']['weight'], 1/7)
        member_weight = ((1-max_weight)/6, max_weight)[slot]
        candidate = observe(retained, novel, (large, maxvit)[slot], member_weight, ~route(control, venues, None))
    metrics = save_validation(output, ids, val_targets, candidate, classes)
    paired = paired_comparison(pd.read_csv(paths[1], dtype={'id': str}), pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    hashes.update({str(path): sha256(path) for path in [archive_path, anchor, *paths]})
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    return {**metrics, 'selected': selected, 'baseline_correct': baseline_correct, 'correct_gain': paired['net_correct'],
            'paired': paired, 'gate_met': selected is not None and paired['net_correct'] >= VALIDATION_GAIN}


def main():
    start = time.perf_counter()
    output, provenance = reserve_run(RUN_ID)
    row = result_row(RUN_ID, 'Codex', provenance, 'large_svm_regularization', REFERENCE, 'D-E094')
    row.update(reference_run=REFERENCE, hypothesis='A better regularization setting improves an existing strong voter')
    completion = {'status': 'failed'}
    try:
        torch.set_num_threads(4)
        snapshot_sources(output)
        write_json(output/'config.json', {'reference': REFERENCE, 'candidates': CANDIDATES, 'members': MEMBERS,
                   'fitting_gain': FITTING_GAIN, 'validation_gain': VALIDATION_GAIN})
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
        row['train_minutes'] = (time.perf_counter()-start)/60
        append_result(row)
        write_json(output/'completion.json', completion)


if __name__ == '__main__':
    main()
