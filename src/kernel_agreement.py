"""Evaluate joint agreement of the two fixed kernel classifiers on close calls."""

import itertools
import json
import time
import traceback

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from .all_member_kernel import RUN_ID as ALL_KERNELS, RECIPES as ALL_RECIPES
from .category_voting import checked_manifest
from .common import load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .final_refit import check_hashes
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import load_component, normalized_features
from .kernel_fusion import RECIPES as LARGE_RECIPES, RUN_ID as LARGE_KERNELS, VIT_CONFIG, kernel_predict, similarity
from .neighbor_vote import leading_pair
from .regularization import paired_comparison
from .seven_member_vote import read
from .train import append_result
from .uncertainty_vote import MEMBERS, RUN_ID as REFERENCE


RUN_ID = 'E082-kernel-agreement-v1'
MARGINS = (0.05, 0.10, 0.20)
CONFIDENCES = (0.55, 0.65)
MINIMUM_GAIN = 3
FIXED_RECIPES = ((LARGE_KERNELS, LARGE_RECIPES, 2), (ALL_KERNELS, ALL_RECIPES, 1))


def agreement(scores, kernels):
    leaders, gap = leading_pair(scores)
    top = np.take_along_axis(kernels, leaders[None, :, :], axis=2)
    fraction = top[:, :, 1]/top.sum(2)
    matches = (kernels.argmax(2) == leaders[None, :, 1]).all(0)
    return leaders, gap, matches, fraction.min(0)


def select(scores, kernels, targets, folds):
    leaders, gap, agree, strength = agreement(scores, kernels)
    before, after = leaders[:, 0] == targets, leaders[:, 1] == targets
    candidates = []
    for margin, confidence in itertools.product(MARGINS, CONFIDENCES):
        change = agree & (gap > 0) & (gap <= margin) & (strength >= confidence)
        delta = (after.astype(int)-before)*change
        gains = [int(delta[folds == fold].sum()) for fold in np.unique(folds)]
        candidates.append({'margin': margin, 'confidence': confidence, 'correct_gain': sum(gains),
                           'fold_gains': gains, 'positive_folds': sum(gain > 0 for gain in gains),
                           'changes': int(change.sum()), 'fixed': int((delta == 1).sum()),
                           'regressed': int((delta == -1).sum())})
    candidates.sort(key=lambda row: (-row['correct_gain'], row['changes'], row['margin'], -row['confidence']))
    rule = next((row for row in candidates if row['correct_gain'] >= MINIMUM_GAIN and row['positive_folds'] >= 2), None)
    return {'selected': rule, 'candidates': candidates, 'kernel_agreement_rows': int(agree.sum())}


def load_fitting():
    folders = [repo_path('outputs')/name for name, _, _ in FIXED_RECIPES]
    fits = []
    hashes = {}
    for folder, (_, recipes, index) in zip(folders, FIXED_RECIPES, strict=True):
        metrics = read(folder/'metrics.json')
        if metrics['selected']['recipe_index'] != index or metrics['selected']['recipe'] != recipes[index]:
            raise ValueError('A source run does not match its fixed fitting-selected kernel')
        path = folder/'fitting_probabilities.npz'
        hashes[str(path)] = sha256(path)
        with np.load(path, allow_pickle=False) as archive:
            fits.append((archive['baseline'], archive['targets'], archive['fold_ids'], archive['candidates'][index]))
    (base, targets, folds, first), (same_base, same_targets, same_folds, second) = fits
    np.testing.assert_allclose(base, same_base, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(targets, same_targets)
    np.testing.assert_array_equal(folds, same_folds)
    return base, targets, folds, np.stack([first, second]), hashes


def predict_kernels(fit, val, classes, metadata, config, targets, hashes):
    manifest = checked_manifest(repo_path(config['source_manifest']))
    components = [member['component'] for member in manifest['config']['members']]
    components.extend(load_config(repo_path(file))['component'] for file in [*(item[0] for item in MEMBERS), VIT_CONFIG])
    pinned = {}
    for name, _, _ in FIXED_RECIPES:
        pinned.update(read(repo_path('outputs')/name/'input_sha256.json'))
    train_blocks, val_blocks = [], []
    for spec in components:
        _, (training, validation), inputs = load_component(spec, fit, val, classes, metadata)
        if any(pinned.get(path) != digest for path, digest in inputs.items()):
            raise ValueError('Validation kernel feature cache differs from the fixed source')
        hashes.update(inputs)
        train_blocks.append(normalized_features([training]).numpy())
        val_blocks.append(normalized_features([validation]).numpy())
    members = []
    for (_, recipes, index), blocks in zip(FIXED_RECIPES, ([5, 6, 7], range(7)), strict=True):
        reference = [train_blocks[i] for i in blocks]
        query = [val_blocks[i] for i in blocks]
        recipe = recipes[index]
        members.append(kernel_predict(similarity(reference, reference, len(reference)), similarity(reference, query, len(reference)),
                                      targets, len(classes), recipe))
    return np.stack(members)


def evaluate(output):
    config = load_config(repo_path('configs/e047_final_refit.yaml'))
    fit, val, classes, metadata = load_training_records(repo_path(config['data_directory']), repo_path(config['split_directory']))
    control, targets, folds, kernels, hashes = load_fitting()
    if targets.tolist() != [classes.index(label) for label in fit.label]:
        raise ValueError('Fitting target order differs from the shared loader')
    base_dir = repo_path('outputs')/REFERENCE
    baseline = read(base_dir/'metrics.json')
    selection = select(control, kernels, targets, folds)
    write_json(output/'selection.json', selection)
    rule = selection['selected']
    path = base_dir/'val_predictions.csv'
    ids, validation_targets, (scores,) = load_prediction_arrays([path], val, classes)
    if rule is not None:
        votes = predict_kernels(fit, val, classes, metadata, config, targets, hashes)
        leaders, gap, agree, strength = agreement(scores, votes)
        change = np.flatnonzero(agree & (gap > 0) & (gap <= rule['margin']) & (strength >= rule['confidence']))
        scores[change[:, None], leaders[change]] = scores[change[:, None], leaders[change, ::-1]]
    metrics = save_validation(output, ids, validation_targets, scores, classes)
    paired = paired_comparison(pd.read_csv(path, dtype={'id': str}), pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    gain = paired['net_correct']
    if metrics['correct']-gain != baseline['correct']:
        raise ValueError('Shared validation control differs from E062')
    hashes[str(path)] = sha256(path)
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    return {**metrics, 'baseline_correct': baseline['correct'], 'selected': rule, 'correct_gain': gain,
            'paired': paired, 'gate_met': rule is not None and gain >= MINIMUM_GAIN}


def main():
    start = time.perf_counter()
    output, provenance = reserve_run(RUN_ID)
    row = result_row(RUN_ID, 'Codex', provenance, 'conditional_kernel_agreement', REFERENCE, 'D-E082')
    row.update(hypothesis='Two kernels agree on correct runner-up labels', reference_run=REFERENCE)
    completion = {'status': 'failed'}
    try:
        torch.set_num_threads(2)
        snapshot_sources(output)
        write_json(output/'config.json', {'reference': REFERENCE, 'sources': [[name, index] for name, _, index in FIXED_RECIPES],
                   'margins': MARGINS, 'support': CONFIDENCES, 'minimum_gain': MINIMUM_GAIN})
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
