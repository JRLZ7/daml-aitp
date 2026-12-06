"""Evaluate fitting-selected feature channels with a small ridge classifier."""

import itertools
import json
import time
import traceback

import numpy as np
from scipy.linalg import solve
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import torch

from .common import write_json
from .finetune import reserve_run, result_row, snapshot_sources
from .shrunk_class_vote import BLENDS, CONFIGURATIONS, FITTING_GAIN, MARGIN, REFERENCE, VALIDATION_GAIN, evaluate
from .train import append_result


RUN_ID = 'E091-supervised-feature-selection-v1'
DIMENSIONS = (512, 1024)
PENALTIES = (0.50, 2.0)
TEMPERATURE = 0.10


def rank_features(training, labels, classes):
    mean = training.mean(0, dtype=np.float64)
    residuals = training-mean
    total = np.einsum('ij,ij->j', residuals, residuals)
    between = np.zeros(len(mean))
    for label in range(classes):
        rows = residuals[labels == label]
        between += len(rows)*np.square(rows.mean(0))
    relevance = between/np.maximum(total-between, 1e-12)
    order = np.argsort(-relevance, kind='stable')
    return order, mean, np.maximum(np.sqrt(total/(len(training)-1)), 1e-9)


def ridge(training, queries, labels, classes, dimensions, penalty, ranking):
    order, mean, scale = ranking
    selected = order[:dimensions]
    scale = scale[selected]*np.sqrt(dimensions)
    inputs = (training[:, selected]-mean[selected])/scale
    queries = (queries[:, selected]-mean[selected])/scale
    targets = np.eye(classes)[labels]
    center = targets.mean(0)
    gram = inputs.T @ inputs
    gram[np.diag_indices_from(gram)] += penalty
    coefficients = solve(gram, inputs.T @ (targets-center), assume_a='pos')
    return softmax((queries @ coefficients+center)/TEMPERATURE, axis=1)


def predict(training, queries, labels, classes, rule):
    if not len(queries):
        return np.empty((0, classes))
    ranking = rank_features(training, labels, classes)
    return ridge(training, queries, labels, classes, rule['dimensions'], rule['penalty'], ranking)


def select(features, control, targets, folds, classes, allowed):
    rules = list(itertools.product(DIMENSIONS, PENALTIES, BLENDS))
    predictions = np.repeat(control.argmax(1)[None], len(rules), axis=0)
    partitions = [folds == fold for fold in np.unique(folds)]
    for heldout in partitions:
        training, labels = features[~heldout], targets[~heldout]
        active = heldout & allowed
        if not active.any():
            continue
        queries = features[active]
        ranking = rank_features(training, labels, classes)
        scores = {(dim, penalty): ridge(training, queries, labels, classes, dim, penalty, ranking)
                  for dim, penalty in itertools.product(DIMENSIONS, PENALTIES)}
        for index, (dim, penalty, blend) in enumerate(rules):
            predictions[index, active] = ((1-blend)*control[active]+blend*scores[dim, penalty]).argmax(1)
    before = control.argmax(1)
    candidates = []
    for index, (dim, penalty, blend) in enumerate(rules):
        predicted = predictions[index]
        delta = (predicted == targets).astype(int)-(before == targets)
        gains = [int(delta[heldout].sum()) for heldout in partitions]
        candidates.append({'dimensions': dim, 'penalty': penalty, 'blend': blend, 'order': index,
                           'correct_gain': sum(gains), 'fold_gains': gains, 'positive_folds': sum(gain > 0 for gain in gains),
                           'changed': int((predicted != before).sum()), 'fixed': int((delta == 1).sum()),
                           'regressed': int((delta == -1).sum())})
    candidates.sort(key=lambda row: (-row['correct_gain'], row['changed'], row['order']))
    selected = next((row for row in candidates if row['correct_gain'] >= FITTING_GAIN and row['positive_folds'] >= 2), None)
    return {'selected': selected, 'candidates': candidates, 'eligible': int(allowed.sum())}


def main():
    start = time.perf_counter()
    output, provenance = reserve_run(RUN_ID)
    row = result_row(RUN_ID, 'Codex', provenance, 'supervised_feature_selection_ridge', REFERENCE, 'D-E091')
    row.update(reference_run=REFERENCE, hypothesis='Channels selected by class separation resolve close non-venue calls')
    completion = {'status': 'failed'}
    try:
        torch.set_num_threads(2)
        snapshot_sources(output)
        write_json(output/'config.json', {'reference': REFERENCE, 'features': CONFIGURATIONS, 'dimensions': DIMENSIONS,
                   'penalties': PENALTIES, 'blends': BLENDS, 'margin': MARGIN, 'temperature': TEMPERATURE,
                   'fitting_gain': FITTING_GAIN, 'validation_gain': VALIDATION_GAIN})
        with threadpool_limits(limits=2):
            metrics = evaluate(output, selector=select, predictor=predict)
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
