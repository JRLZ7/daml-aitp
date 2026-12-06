"""Test venue pair specialists on close calls that include a third-ranked venue."""

import itertools
import json
import time
import traceback

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from .common import load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .final_refit import check_hashes
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import load_component, normalized_features
from .kernel_fusion import RUN_ID as KERNEL_RUN, VIT_CONFIG
from .member_pooling import RUN_ID as ARCHIVE_RUN, base_weights
from .regularization import paired_comparison
from .seven_member_vote import read
from .train import append_result
from .uncertainty_vote import MEMBERS, RUN_ID as CONTROL
from .venue_specialist import LABELS, PAIR_RUN_ID as REFERENCE, apply_pairs, fitting_specialist, train_specialist


RUN_ID = 'E092-venue-third-label-v1'
MARGINS = (0.10, 0.20)
MINIMUM_GAIN = 2


def apply(control, retained, pairs, venue_ids, weight, margin):
    leaders = np.argsort(-control, axis=1, kind='stable')[:, :3]
    venue = np.isin(leaders, venue_ids)
    leading_probs = np.take_along_axis(control, leaders, axis=1)
    eligible = (venue.sum(1) == 2) & ~venue[:, :2].all(1) & (leading_probs[:, 0]-leading_probs[:, 2] <= margin)
    candidate = retained.copy()
    for ids, novel in pairs:
        routed = eligible & (np.isin(leaders, ids).sum(1) == 2)
        old = retained[np.ix_(routed, ids)]
        candidate[np.ix_(routed, ids)] = (1-weight)*old+weight*old.sum(1, keepdims=True)*novel[routed]
    return candidate, int(eligible.sum())


def select(control, retained, pairs, venue_ids, weight, targets, folds):
    before = retained.argmax(1)
    candidates = []
    for margin in MARGINS:
        scores, routed = apply(control, retained, pairs, venue_ids, weight, margin)
        predicted = scores.argmax(1)
        delta = (predicted == targets).astype(int)-(before == targets)
        gains = [int(delta[folds == fold].sum()) for fold in np.unique(folds)]
        candidates.append({'margin': margin, 'routed': routed, 'correct_gain': sum(gains), 'fold_gains': gains,
                           'positive_folds': sum(gain > 0 for gain in gains), 'changed': int((predicted != before).sum()),
                           'fixed': int((delta == 1).sum()), 'regressed': int((delta == -1).sum())})
    candidates.sort(key=lambda row: (-row['correct_gain'], row['changed'], row['margin']))
    selected = next((row for row in candidates if row['correct_gain'] >= MINIMUM_GAIN and row['positive_folds'] >= 2), None)
    return {'selected': selected, 'candidates': candidates}


def evaluate(output):
    cfg = load_config(repo_path('configs/e047_final_refit.yaml'))
    fit, val, classes, metadata = load_training_records(repo_path(cfg['data_directory']), repo_path(cfg['split_directory']))
    root = repo_path('outputs')
    venue_ids = np.sort([classes.index(label) for label in LABELS])
    pairs = [np.asarray(ids) for ids in itertools.combinations(venue_ids, 2)]
    pinned = read(root/KERNEL_RUN/'input_sha256.json')
    hashes, train_blocks, val_blocks = {}, [], []
    for config in [*(file for file, _ in MEMBERS), VIT_CONFIG]:
        _, (training, validation), inputs = load_component(load_config(repo_path(config))['component'], fit, val, classes, metadata)
        if any(pinned.get(path) != digest for path, digest in inputs.items()):
            raise ValueError('A venue feature cache differs from its verified input')
        hashes.update(inputs)
        train_blocks.append(training)
        val_blocks.append(validation)
    values = normalized_features(train_blocks).numpy()
    fitting_path = root/ARCHIVE_RUN/'member_fitting_probabilities.npz'
    with np.load(fitting_path, allow_pickle=False) as archive:
        targets, folds, voters = (archive[key] for key in ('targets', 'folds', 'probabilities'))
        if (archive['ids'].tolist() != fit.id.tolist() or archive['classes'].tolist() != classes or
                targets.tolist() != [classes.index(label) for label in fit.label]):
            raise ValueError('Stored fitting decisions differ from the shared split')
    e062 = read(root/CONTROL/'selection.json')['selected']
    e077 = read(root/REFERENCE/'selection.json')['selected']
    control = base_weights(voters, e062)[0]
    approximations = [(ids, fitting_specialist(values, targets, folds, ids)) for ids in pairs]
    retained = apply_pairs(control, approximations, e077['weight'])
    selection = select(control, retained, approximations, venue_ids, e077['weight'], targets, folds)
    write_json(output/'selection.json', selection)

    paths = [root/run/'val_predictions.csv' for run in (CONTROL, REFERENCE)]
    ids, validation_targets, (control, retained) = load_prediction_arrays(paths, val, classes)
    baseline_correct = read(root/REFERENCE/'metrics.json')['correct']
    if int((retained.argmax(1) == validation_targets).sum()) != baseline_correct:
        raise ValueError('Validation control differs from E077')
    candidate, routed = retained, 0
    selected = selection['selected']
    if selected is not None:
        evaluation = normalized_features(val_blocks).numpy()
        predictions = [(ids, train_specialist(values, targets, ids).predict_proba(evaluation)) for ids in pairs]
        np.testing.assert_allclose(apply_pairs(control, predictions, e077['weight']), retained, atol=1e-12, rtol=0)
        candidate, routed = apply(control, retained, predictions, venue_ids, e077['weight'], selected['margin'])
    metrics = save_validation(output, ids, validation_targets, candidate, classes)
    paired = paired_comparison(pd.read_csv(paths[-1], dtype={'id': str}), pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    hashes.update({str(path): sha256(path) for path in [*paths, fitting_path, root/REFERENCE/'selection.json']})
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    return {**metrics, 'selected': selected, 'baseline_correct': baseline_correct, 'correct_gain': paired['net_correct'],
            'routed': routed, 'paired': paired, 'gate_met': selected is not None and paired['net_correct'] >= MINIMUM_GAIN}


def main():
    start = time.perf_counter()
    output, provenance = reserve_run(RUN_ID)
    row = result_row(RUN_ID, 'Codex', provenance, 'venue_third_label', REFERENCE, 'D-E092')
    row.update(reference_run=REFERENCE, hypothesis='Venue expertise resolves tightly ranked third-label decisions')
    completion = {'status': 'failed'}
    try:
        torch.set_num_threads(2)
        snapshot_sources(output)
        write_json(output/'config.json', {'reference': REFERENCE, 'margins': MARGINS, 'minimum_gain': MINIMUM_GAIN})
        with threadpool_limits(limits=2):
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
