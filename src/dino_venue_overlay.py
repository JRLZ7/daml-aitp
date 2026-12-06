"""Preserve validated venue decisions when testing a fixed DINO vote."""

import json
import time
import traceback

import numpy as np
import pandas as pd

from .caformer_vote import DINO_RUN, combine
from .common import load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .final_refit import check_hashes
from .finetune import reserve_run, result_row, snapshot_sources
from .member_pooling import RUN_ID as ARCHIVE_RUN, base_weights
from .regularization import paired_comparison
from .seven_member_vote import read
from .train import append_result
from .uncertainty_vote import RUN_ID as CONTROL
from .venue_specialist import LABELS, PAIR_RUN_ID as REFERENCE, route


RUN_ID = 'E093-dino-venue-overlay-v1'
VALIDATION_GAIN = 2


def evaluate(output, dino_rule):
    config = load_config(repo_path('configs/e047_final_refit.yaml'))
    fit, val, classes, _ = load_training_records(repo_path(config['data_directory']), repo_path(config['split_directory']))
    venue = np.asarray([classes.index(label) for label in LABELS])
    root = repo_path('outputs')
    anchor = root/CONTROL/'selection.json'
    prior = read(anchor)
    base_file = root/ARCHIVE_RUN/'member_fitting_probabilities.npz'
    dino_file = root/DINO_RUN/'dino_fitting_probabilities.npz'
    with np.load(base_file, allow_pickle=False) as base, np.load(dino_file, allow_pickle=False) as dino:
        ids, targets, folds, members = (base[name] for name in ('ids', 'targets', 'folds', 'probabilities'))
        if (ids.tolist() != fit.id.tolist() or base['classes'].tolist() != classes or
                targets.tolist() != [classes.index(label) for label in fit.label]):
            raise ValueError('Fitting archive class or row order differs')
        np.testing.assert_array_equal(dino['ids'], ids)
        np.testing.assert_array_equal(dino['folds'], folds)
        control, weights = base_weights(members, prior['selected'])
        alternate = combine(control, members, weights, dino['probabilities'], dino_rule)
    base_correct = control.argmax(1) == targets
    expected = [row['seven_correct']+gain for row, gain in zip(prior['equal_fitting_folds'], prior['selected']['fold_deltas'], strict=True)]
    if [int((base_correct & (folds == fold)).sum()) for fold in np.unique(folds)] != expected:
        raise ValueError('Fitting baseline does not match E062')
    delta = ((alternate.argmax(1) == targets).astype(int)-base_correct)*~route(control, venue, None)
    gains = [int(delta[folds == fold].sum()) for fold in np.unique(folds)]
    fitting_pass = sum(gains) > 0 and sum(gain > 0 for gain in gains) >= 2
    selection = {'fixed_rule': dino_rule, 'fitting_gains': gains, 'fitting_pass': fitting_pass,
                 'fitting_fixed': int((delta == 1).sum()), 'fitting_regressed': int((delta == -1).sum())}
    write_json(output/'selection.json', selection)

    paths = [root/run/'val_predictions.csv' for run in (CONTROL, REFERENCE, DINO_RUN)]
    ids, validation_targets, (control, incumbent, alternate) = load_prediction_arrays(paths, val, classes)
    outside = ~route(control, venue, None)
    np.testing.assert_allclose(incumbent[outside], control[outside], atol=1e-12, rtol=0)
    baseline_correct = read(root/REFERENCE/'metrics.json')['correct']
    if int((incumbent.argmax(1) == validation_targets).sum()) != baseline_correct:
        raise ValueError('Shared validation does not reproduce E077')
    candidate = incumbent.copy()
    if fitting_pass:
        candidate[outside] = alternate[outside]
    metrics = save_validation(output, ids, validation_targets, candidate, classes)
    paired = paired_comparison(pd.read_csv(paths[1], dtype={'id': str}), pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    hashes = {str(path): sha256(path) for path in [anchor, base_file, dino_file, *paths, root/DINO_RUN/'selection.json']}
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    return {**metrics, **selection, 'baseline_correct': baseline_correct, 'correct_gain': paired['net_correct'], 'paired': paired,
            'gate_met': fitting_pass and paired['net_correct'] >= VALIDATION_GAIN}


def main():
    started = time.perf_counter()
    selection = read(repo_path('outputs')/DINO_RUN/'selection.json')
    rule = selection['selected']
    if rule is None:
        print('No DINO rule passed the original fitting selection.')
        return
    output, provenance = reserve_run(RUN_ID)
    row = result_row(RUN_ID, 'Codex', provenance, 'dino_venue_overlay', DINO_RUN, 'D-E093')
    row.update(reference_run=REFERENCE, hypothesis='Keeping the existing venue specialist strengthens the DINO vote')
    completion = {'status': 'failed'}
    try:
        snapshot_sources(output)
        write_json(output/'config.json', {'reference': REFERENCE, 'dino_source': DINO_RUN, 'fixed_rule': rule,
                   'validation_gain': VALIDATION_GAIN})
        metrics = evaluate(output, rule)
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
