"""Compare an additional higher-resolution ConvNeXt view on close calls."""

import itertools
import json
import time
import traceback

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from .classifier_screen import probabilities
from .common import load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .final_refit import check_hashes, fit_svm
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import load_component, normalized_features
from .member_pooling import RUN_ID as MEMBER_ARCHIVE, base_weights
from .regularization import paired_comparison
from .selective_flip import HIGH_RESOLUTION, additional_features, gap, image_sizes, record_images
from .seven_member_vote import read
from .train import append_result
from .uncertainty_vote import MEMBERS, RUN_ID as CONTROL, combine
from .venue_specialist import LABELS, PAIR_RUN_ID as REFERENCE, route


RUN_ID = 'E085-high-resolution-close-vote-v1'
VOTER = 5
MARGINS = (0.05, 0.15)
BLENDS = (0.25, 0.50)
FITTING_GAIN = 3
VALIDATION_GAIN = 2


def eligible(scores, records, data, venue_ids, margin):
    close = (gap(scores) <= margin) & ~route(scores, venue_ids, None)
    if close.any():
        close[close] = image_sizes(records.loc[close], data).min(1) >= HIGH_RESOLUTION
    return close


def select(control, alternatives, fitted, targets, folds):
    baseline = control.argmax(1)
    candidates = []
    for margin, blend in itertools.product(MARGINS, BLENDS):
        change = fitted & (gap(control) <= margin)
        scored = control.copy()
        scored[change] += blend*alternatives[change]
        predicted = scored.argmax(1)
        delta = (predicted == targets).astype(int)-(baseline == targets)
        gains = [int(delta[folds == folder].sum()) for folder in np.unique(folds)]
        candidates.append({'margin': margin, 'blend': blend, 'correct_gain': sum(gains), 'fold_gains': gains,
                           'positive_folds': sum(gain > 0 for gain in gains), 'routed': int(change.sum()),
                           'changed': int((predicted != baseline).sum()), 'fixed': int((delta == 1).sum()),
                           'regressed': int((delta == -1).sum())})
    candidates.sort(key=lambda row: (-row['correct_gain'], row['changed'], row['margin'], row['blend']))
    selected = next((row for row in candidates if row['correct_gain'] >= FITTING_GAIN and row['positive_folds'] >= 2), None)
    return {'selected': selected, 'candidates': candidates}


def evaluate(output):
    config = load_config(repo_path('configs/e047_final_refit.yaml'))
    data = repo_path(config['data_directory'])
    fit, val, classes, metadata = load_training_records(data, repo_path(config['split_directory']))
    venue_ids = np.asarray([classes.index(label) for label in LABELS])
    classifier_config, member_id = MEMBERS[0]
    source = load_config(repo_path(classifier_config))
    member_dir = repo_path('outputs')/member_id
    bundle_path = member_dir/'best_bundle.joblib'
    hashes = {str(bundle_path): read(member_dir/'metrics.json')['bundle_sha256']}
    check_hashes(hashes)
    bundle = joblib.load(bundle_path)
    _, (fit_features, _), inputs = load_component(source['component'], fit, val, classes, metadata)
    if any(bundle['input_sha256'].get(path) != digest for path, digest in inputs.items()):
        raise ValueError('ConvNeXt input hashes differ from the fitted SVM')
    hashes.update(inputs)
    control_dir = repo_path('outputs')/CONTROL
    prior = read(control_dir/'selection.json')
    control_rule = prior['selected']
    archive_path = repo_path('outputs')/MEMBER_ARCHIVE/'member_fitting_probabilities.npz'
    with np.load(archive_path, allow_pickle=False) as archive:
        ids, targets, folds, voters = (archive[name] for name in ('ids', 'targets', 'folds', 'probabilities'))
        if (ids.tolist() != fit.id.tolist() or archive['classes'].tolist() != classes or
                targets.tolist() != [classes.index(label) for label in fit.label]):
            raise ValueError('Stored fitting archive IDs or classes differ')
    baseline, weights = base_weights(voters, control_rule)
    expected = [row['seven_correct']+gain for row, gain in zip(prior['equal_fitting_folds'], control_rule['fold_deltas'], strict=True)]
    if [int(((baseline.argmax(1) == targets) & (folds == fold)).sum()) for fold in np.unique(folds)] != expected:
        raise ValueError('Stored fitting control differs from E062')
    fitted = eligible(baseline, fit, data, venue_ids, max(MARGINS))
    high = additional_features(classifier_config, fit.loc[fitted], classes, metadata, data, hashes, ('high_resolution',))[0]
    print(f'Extracted {len(high)} higher-resolution fitting views', flush=True)
    record_images(fit.loc[fitted], data, hashes)
    offsets = np.full(len(fit), -1)
    offsets[fitted] = np.arange(fitted.sum())
    adjustment = np.zeros_like(baseline)
    fold_path = member_dir/'fitting_cv_folds.json'
    for fold in read(fold_path):
        heldout = folds == fold['fold']
        if set(ids[heldout]) != set(fold['heldout_ids']) or set(ids[~heldout]) != set(fold['fitting_ids']):
            raise ValueError('ConvNeXt calibration folds differ from the cached ensemble folds')
        mask = fitted & heldout
        if mask.any():
            estimator, _ = fit_svm(bundle, fit_features[~heldout], targets[~heldout], classes, metadata, source['seed'])
            center = probabilities(estimator, normalized_features([fit_features[mask]]).double().numpy(), len(classes))
            np.testing.assert_allclose(center, voters[VOTER, mask], rtol=0, atol=1e-12)
            novel = probabilities(estimator, high[offsets[mask]], len(classes))
            adjustment[mask] = weights[mask, VOTER, None]*(novel-center)
    selection = select(baseline, adjustment, fitted, targets, folds)
    write_json(output/'selection.json', selection)

    retained_dir = repo_path('outputs')/REFERENCE
    paths = [control_dir/'val_predictions.csv', retained_dir/'val_predictions.csv', member_dir/'val_predictions.csv',
             repo_path('outputs/E053-large-six-member-equal-v1/val_predictions.csv'),
             repo_path('outputs')/MEMBERS[1][1]/'val_predictions.csv']
    ids, targets, (control, retained, center, six, maxvit) = load_prediction_arrays(paths, val, classes)
    rebuilt, active = combine(six, maxvit, control_rule)
    np.testing.assert_allclose(rebuilt, control, rtol=0, atol=1e-12)
    old_count = read(retained_dir/'metrics.json')['correct']
    if int((retained.argmax(1) == targets).sum()) != old_count:
        raise ValueError('Stored validation baseline differs from E077')
    rule = selection['selected']
    predictions = retained.copy()
    routed = 0
    if rule is not None:
        change = eligible(control, val, data, venue_ids, rule['margin'])
        routed = int(change.sum())
        if routed:
            high = additional_features(classifier_config, val.loc[change], classes, metadata, data, hashes, ('high_resolution',))[0]
            novel = probabilities(bundle['classifier'], high, len(classes))
            weight = (1-np.where(active, control_rule['weight'], 1/7))/6
            predictions[change] += rule['blend']*weight[change, None]*(novel-center[change])
            record_images(val.loc[change], data, hashes)
    metrics = save_validation(output, ids, targets, predictions, classes)
    paired = paired_comparison(pd.read_csv(paths[1], dtype={'id': str}), pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    hashes.update({str(path): sha256(path) for path in [archive_path, fold_path, *paths]})
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    gain = paired['net_correct']
    return {**metrics, 'baseline_correct': old_count, 'correct_gain': gain, 'selected': rule, 'routed': routed,
            'paired': paired, 'gate_met': rule is not None and gain >= VALIDATION_GAIN}


def main():
    started = time.perf_counter()
    output, provenance = reserve_run(RUN_ID)
    row = result_row(RUN_ID, 'Codex', provenance, 'convnext_high_resolution_view', MEMBERS[0][1], 'D-E085')
    row.update(reference_run=REFERENCE, hypothesis='Additional native detail resolves close non-venue decisions')
    completion = {'status': 'failed'}
    try:
        torch.set_num_threads(4)
        snapshot_sources(output)
        write_json(output/'config.json', {'reference': REFERENCE, 'member': MEMBERS[0][1], 'resolution': HIGH_RESOLUTION,
                   'margins': MARGINS, 'blends': BLENDS, 'fitting_gain': FITTING_GAIN, 'validation_gain': VALIDATION_GAIN})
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
