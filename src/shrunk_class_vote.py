"""Measure shrunk class-specific covariance as evidence on close calls."""

import argparse
import itertools
import json
import time
import traceback

import numpy as np
import pandas as pd
import torch
from scipy.linalg import cholesky, solve_triangular
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedShuffleSplit
from threadpoolctl import threadpool_limits

from .caformer_vote import CONFIG as CAFORMER_CONFIG, RUN_ID as CAFORMER_VOTE, SWIN_CONFIG, SWIN_RUN
from .common import load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .final_refit import check_hashes
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import load_component, normalized_features
from .kernel_fusion import RUN_ID as LARGE_KERNEL, VIT_CONFIG
from .member_pooling import RUN_ID as MEMBER_ARCHIVE, base_weights
from .regularization import paired_comparison
from .selective_flip import gap
from .seven_member_vote import read
from .train import append_result
from .uncertainty_vote import MEMBERS, RUN_ID as CONTROL
from .venue_specialist import LABELS, PAIR_RUN_ID as REFERENCE, route


RUN_ID = 'E086-shrunk-class-distributions-v1'
BAGGED_RUN_ID = 'E090-bagged-class-distributions-v1'
DIMENSIONS = (48, 96)
CLASS_FRACTIONS = (0.10, 0.40)
BLENDS = (0.15, 0.30)
TEMPERATURE = 4.0
MARGIN = 0.20
BAGGED_MARGIN = 0.15
BAGGED_DIMENSIONS = 48
BAGGED_CLASS_FRACTION = 0.40
BAG_COUNT = 3
BAG_FRACTION = 0.80
FITTING_GAIN = 3
VALIDATION_GAIN = 2
CONFIGURATIONS = tuple(path for path, _ in MEMBERS) + (VIT_CONFIG, CAFORMER_CONFIG, SWIN_CONFIG)


def projected_features(training, queries, dimensions):
    projection = PCA(n_components=dimensions, svd_solver='randomized', random_state=42)
    fitted = projection.fit_transform(training).astype(np.float64)
    queried = projection.transform(queries).astype(np.float64) if len(queries) else np.empty((0, dimensions))
    return fitted, queried


def class_votes(training, queries, labels, class_count, fraction):
    means, scatters, counts = [], [], []
    for label in range(class_count):
        selected = training[labels == label]
        if len(selected) < 2:
            raise ValueError('Class covariance requires at least two fitting rows per class')
        mean = selected.mean(0)
        residual = selected-mean
        means.append(mean)
        scatters.append(residual.T @ residual)
        counts.append(len(selected)-1)
    pooled = sum(scatters)/sum(counts)
    shrinkage = np.trace(pooled)/len(pooled)
    pooled = 0.95*pooled + 0.05*shrinkage*np.eye(len(pooled))
    scores = np.empty((len(queries), class_count))
    if not len(queries):
        return scores
    for label, (mean, scatter, count) in enumerate(zip(means, scatters, counts, strict=True)):
        covariance = (1-fraction)*pooled+fraction*scatter/count
        factor = cholesky(covariance, lower=True)
        residual = solve_triangular(factor, (queries-mean).T, lower=True)
        logdet = 2*np.log(factor.diagonal()).sum()
        scores[:, label] = -0.5*((residual*residual).sum(0)+logdet)
    return softmax(scores/TEMPERATURE, axis=1)


def bagged_votes(training, queries, labels, class_count):
    if not len(queries):
        return np.empty((0, class_count))
    bags = StratifiedShuffleSplit(n_splits=BAG_COUNT, train_size=BAG_FRACTION, random_state=42)
    votes = []
    for rows, _ in bags.split(training, labels):
        projected, evaluated = projected_features(training[rows], queries, BAGGED_DIMENSIONS)
        votes.append(class_votes(projected, evaluated, labels[rows], class_count, BAGGED_CLASS_FRACTION))
    return np.mean(votes, axis=0)


def fitting_selection(features, control, targets, folds, classes, allowed, bagged=False):
    dimensions = (BAGGED_DIMENSIONS,) if bagged else DIMENSIONS
    fractions = (BAGGED_CLASS_FRACTION,) if bagged else CLASS_FRACTIONS
    rules = list(itertools.product(dimensions, fractions, BLENDS))
    scores = np.repeat(control[None], len(rules), axis=0)
    partitions = [folds == fold for fold in np.unique(folds)]
    for heldout in partitions:
        trained = ~heldout
        evaluate = heldout & allowed
        if bagged:
            pooled_votes = {(BAGGED_DIMENSIONS, BAGGED_CLASS_FRACTION):
                            bagged_votes(features[trained], features[evaluate], targets[trained], classes)}
        else:
            training, queries = projected_features(features[trained], features[evaluate], max(dimensions))
            pooled_votes = {(dim, fraction): class_votes(training[:, :dim], queries[:, :dim], targets[trained], classes, fraction)
                            for dim, fraction in itertools.product(dimensions, fractions)}
        for index, (dim, fraction, blend) in enumerate(rules):
            novel = pooled_votes[dim, fraction]
            scores[index, evaluate] = (1-blend)*control[evaluate]+blend*novel
    baseline = control.argmax(1)
    candidates = []
    for index, (dimensions, fraction, blend) in enumerate(rules):
        predictions = scores[index].argmax(1)
        delta = (predictions == targets).astype(int)-(baseline == targets)
        gains = [int(delta[heldout].sum()) for heldout in partitions]
        candidates.append({'dimensions': dimensions, 'class_fraction': fraction, 'blend': blend, 'order': index,
                           'correct_gain': sum(gains), 'fold_gains': gains, 'positive_folds': sum(gain > 0 for gain in gains),
                           'changed': int((predictions != baseline).sum()), 'fixed': int((delta == 1).sum()),
                           'regressed': int((delta == -1).sum())})
    candidates.sort(key=lambda row: (-row['correct_gain'], row['changed'], row['order']))
    best = next((row for row in candidates if row['correct_gain'] >= FITTING_GAIN and row['positive_folds'] >= 2), None)
    return {'selected': best, 'candidates': candidates, 'eligible': int(allowed.sum())}


def evaluate(output, bagged=False, selector=None, predictor=None):
    config = load_config(repo_path('configs/e047_final_refit.yaml'))
    fitting, val, classes, metadata = load_training_records(repo_path(config['data_directory']), repo_path(config['split_directory']))
    venue_ids = np.asarray([classes.index(label) for label in LABELS])
    root = repo_path('outputs')
    pins = {}
    for run in (LARGE_KERNEL, CAFORMER_VOTE, SWIN_RUN):
        pins.update(read(root/run/'input_sha256.json'))
    hashes, fit_blocks, val_blocks = {}, [], []
    for path in CONFIGURATIONS:
        spec = load_config(repo_path(path))['component']
        _, (train, validation), captured = load_component(spec, fitting, val, classes, metadata)
        if any(pins.get(file) != digest for file, digest in captured.items()):
            raise ValueError('A frozen encoder cache differs from its verified input')
        hashes.update(captured)
        fit_blocks.append(train)
        val_blocks.append(validation)
    raw = normalized_features(fit_blocks).numpy()
    archive_path = root/MEMBER_ARCHIVE/'member_fitting_probabilities.npz'
    with np.load(archive_path, allow_pickle=False) as archive:
        voters, targets, folds = (archive[key] for key in ('probabilities', 'targets', 'folds'))
        if (archive['ids'].tolist() != fitting.id.tolist() or archive['classes'].tolist() != classes or
                targets.tolist() != [classes.index(label) for label in fitting.label]):
            raise ValueError('The fitting archive differs from the shared split')
    control_selection = read(root/CONTROL/'selection.json')
    baseline = base_weights(voters, control_selection['selected'])[0]
    expected = [row['seven_correct']+gain for row, gain in zip(control_selection['equal_fitting_folds'],
                   control_selection['selected']['fold_deltas'], strict=True)]
    if [int(((baseline.argmax(1) == targets) & (folds == fold)).sum()) for fold in np.unique(folds)] != expected:
        raise ValueError('The OOF baseline did not reproduce E062 fitting counts')
    margin = BAGGED_MARGIN if bagged else MARGIN
    eligible = (gap(baseline) <= margin) & ~route(baseline, venue_ids, None)
    if selector is None:
        selection = fitting_selection(raw, baseline, targets, folds, len(classes), eligible, bagged)
    else:
        selection = selector(raw, baseline, targets, folds, len(classes), eligible)
    write_json(output/'selection.json', selection)

    paths = [root/name/'val_predictions.csv' for name in (CONTROL, REFERENCE)]
    ids, validation_targets, (control, retained) = load_prediction_arrays(paths, val, classes)
    baseline_correct = read(root/REFERENCE/'metrics.json')['correct']
    if int((retained.argmax(1) == validation_targets).sum()) != baseline_correct:
        raise ValueError('The shared validation baseline differs from E077')
    selected = selection['selected']
    candidate = retained.copy()
    routed = 0
    if selected is not None:
        evaluate = (gap(control) <= margin) & ~route(control, venue_ids, None)
        routed = int(evaluate.sum())
        queries = normalized_features(val_blocks).numpy()[evaluate]
        if predictor is not None:
            novel = predictor(raw, queries, targets, len(classes), selected)
        elif bagged:
            novel = bagged_votes(raw, queries, targets, len(classes))
        else:
            trained, queried = projected_features(raw, queries, max(DIMENSIONS))
            dim = selected['dimensions']
            novel = class_votes(trained[:, :dim], queried[:, :dim], targets, len(classes), selected['class_fraction'])
        blend = selected['blend']
        candidate[evaluate] = (1-blend)*retained[evaluate]+blend*novel
    metrics = save_validation(output, ids, validation_targets, candidate, classes)
    paired = paired_comparison(pd.read_csv(paths[-1], dtype={'id': str}),
                               pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    hashes.update({str(path): sha256(path) for path in [archive_path, *paths]})
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    return {**metrics, 'selected': selected, 'baseline_correct': baseline_correct, 'correct_gain': paired['net_correct'],
            'paired': paired, 'routed': routed, 'gate_met': selected is not None and paired['net_correct'] >= VALIDATION_GAIN}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bagged', action='store_true')
    args = parser.parse_args()
    run_id = BAGGED_RUN_ID if args.bagged else RUN_ID
    decision = 'D-E090' if args.bagged else 'D-E086'
    started = time.perf_counter()
    output, provenance = reserve_run(run_id)
    row = result_row(run_id, 'Codex', provenance, 'shrunk_class_distributions', REFERENCE, decision)
    row.update(reference_run=REFERENCE, hypothesis='Class-specific feature distributions help close non-venue decisions')
    completion = {'status': 'failed'}
    try:
        torch.set_num_threads(4)
        snapshot_sources(output)
        parameters = ({'dimensions': [BAGGED_DIMENSIONS], 'class_fractions': [BAGGED_CLASS_FRACTION], 'margin': BAGGED_MARGIN,
                       'bag_count': BAG_COUNT, 'bag_fraction': BAG_FRACTION} if args.bagged else
                      {'dimensions': DIMENSIONS, 'class_fractions': CLASS_FRACTIONS, 'margin': MARGIN})
        write_json(output/'config.json', {'reference': REFERENCE, 'features': CONFIGURATIONS, **parameters,
                   'blends': BLENDS, 'temperature': TEMPERATURE,
                   'fitting_gain': FITTING_GAIN, 'validation_gain': VALIDATION_GAIN})
        with threadpool_limits(limits=4):
            metrics = evaluate(output, args.bagged)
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
