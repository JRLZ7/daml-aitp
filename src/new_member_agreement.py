"""Test Swin and CAFormer jointly on non-venue close calls."""

import itertools
import json
import time
import traceback

import numpy as np
import pandas as pd

from .caformer_vote import NEW_MEMBER as CAFORMER, RUN_ID as CAFORMER_VOTE, SWIN_MEMBER, SWIN_RUN
from .common import load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .final_refit import check_hashes
from .finetune import reserve_run, result_row, snapshot_sources
from .kernel_agreement import agreement
from .member_pooling import RUN_ID as MEMBER_ARCHIVE, base_weights
from .regularization import paired_comparison
from .seven_member_vote import read
from .train import append_result
from .uncertainty_vote import RUN_ID as CONTROL
from .venue_specialist import LABELS, PAIR_RUN_ID as REFERENCE, route


RUN_ID = 'E084-swin-caformer-close-vote-v1'
MARGINS = (0.10, 0.20)
RECIPES = ({'weight': 0.15}, {'weight': 0.25}, {'pair_support': 0.55})
FITTING_GAIN = 3
VALIDATION_GAIN = 2


def apply(control, retained, members, venue_ids, rule):
    leaders, gaps, agree, strength = agreement(control, members)
    active = (gaps > 0) & (gaps <= rule['margin']) & ~route(control, venue_ids, None)
    scores = retained.copy()
    if 'weight' in rule:
        weight = rule['weight']
        scores[active] = (1-weight)*retained[active]+weight*members[:, active].mean(0)
    else:
        changed = np.flatnonzero(active & agree & (strength >= rule['pair_support']))
        scores[changed[:, None], leaders[changed]] = retained[changed[:, None], leaders[changed, ::-1]]
    return scores


def select(control, members, targets, folds, venue_ids):
    original = control.argmax(1)
    candidates = []
    for margin, (index, recipe) in itertools.product(MARGINS, enumerate(RECIPES)):
        rule = {**recipe, 'margin': margin}
        predicted = apply(control, control, members, venue_ids, rule).argmax(1)
        delta = (predicted == targets).astype(int)-(original == targets)
        gains = [int(delta[folds == fold].sum()) for fold in np.unique(folds)]
        candidates.append({**rule, 'order': index, 'correct_gain': sum(gains), 'fold_gains': gains,
                           'positive_folds': sum(gain > 0 for gain in gains), 'changed': int((original != predicted).sum()),
                           'fixed': int((delta == 1).sum()), 'regressed': int((delta == -1).sum())})
    candidates.sort(key=lambda item: (-item['correct_gain'], item['changed'], item['margin'], item['order']))
    selected = next((item for item in candidates if item['correct_gain'] >= FITTING_GAIN and item['positive_folds'] >= 2), None)
    return {'selected': selected, 'candidates': candidates}


def evaluate(output):
    config = load_config(repo_path('configs/e047_final_refit.yaml'))
    fit, val, classes, _ = load_training_records(repo_path(config['data_directory']), repo_path(config['split_directory']))
    venue_ids = np.asarray([classes.index(label) for label in LABELS])
    source = repo_path('outputs')
    control_dir = source/CONTROL
    prior = read(control_dir/'selection.json')
    archive_path = source/MEMBER_ARCHIVE/'member_fitting_probabilities.npz'
    with np.load(archive_path, allow_pickle=False) as archive:
        ids, targets, folds, voters = (archive[key] for key in ('ids', 'targets', 'folds', 'probabilities'))
        if (ids.tolist() != fit.id.tolist() or archive['classes'].tolist() != classes or
                targets.tolist() != [classes.index(label) for label in fit.label]):
            raise ValueError('Old fitting vote IDs or classes differ')
    baseline = base_weights(voters, prior['selected'])[0]
    expected = [row['seven_correct']+gain for row, gain in zip(prior['equal_fitting_folds'], prior['selected']['fold_deltas'], strict=True)]
    if [int(((baseline.argmax(1) == targets) & (folds == fold)).sum()) for fold in np.unique(folds)] != expected:
        raise ValueError('Fitting baseline differs from E062')
    new_paths = [source/SWIN_RUN/'swin_fitting_probabilities.npz', source/CAFORMER_VOTE/'caformer_fitting_probabilities.npz']
    scores = []
    for path in new_paths:
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive['ids'], ids)
            np.testing.assert_array_equal(archive['folds'], folds)
            scores.append(archive['probabilities'])
    selection = select(baseline, np.stack(scores), targets, folds, venue_ids)
    write_json(output/'selection.json', selection)

    paths = [control_dir/'val_predictions.csv', source/REFERENCE/'val_predictions.csv',
             source/SWIN_MEMBER/'val_predictions.csv', source/CAFORMER/'val_predictions.csv']
    ids, targets, (control, retained, swin, caformer) = load_prediction_arrays(paths, val, classes)
    outside = ~route(control, venue_ids, None)
    np.testing.assert_allclose(control[outside], retained[outside], rtol=0, atol=1e-12)
    count = read(paths[1].parent/'metrics.json')['correct']
    if int((retained.argmax(1) == targets).sum()) != count:
        raise ValueError('Shared validation does not reproduce E077')
    rule = selection['selected']
    predictions = retained if rule is None else apply(control, retained, np.stack([swin, caformer]), venue_ids, rule)
    np.testing.assert_array_equal(retained[~outside], predictions[~outside])
    metrics = save_validation(output, ids, targets, predictions, classes)
    paired = paired_comparison(pd.read_csv(paths[1], dtype={'id': str}), pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    hashes = {str(path): sha256(path) for path in [archive_path, *new_paths, *paths, control_dir/'selection.json']}
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    gain = paired['net_correct']
    return {**metrics, 'baseline_correct': count, 'correct_gain': gain, 'selected': rule,
            'paired': paired, 'gate_met': rule is not None and gain >= VALIDATION_GAIN}


def main():
    start = time.perf_counter()
    output, provenance = reserve_run(RUN_ID)
    row = result_row(RUN_ID, 'Codex', provenance, 'swin_caformer_close_vote', REFERENCE, 'D-E084')
    row.update(reference_run=REFERENCE, hypothesis='Two independent feature heads resolve close non-venue decisions')
    completion = {'status': 'failed'}
    try:
        snapshot_sources(output)
        write_json(output/'config.json', {'reference': REFERENCE, 'sources': [SWIN_MEMBER, CAFORMER], 'recipes': RECIPES,
                   'margins': MARGINS, 'fitting_gain': FITTING_GAIN, 'validation_gain': VALIDATION_GAIN})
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
