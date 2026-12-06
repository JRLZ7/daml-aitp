"""Evaluate a regularized, fitting-only correction to the top two E062 labels."""

import json
import time
import traceback

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from .classwise_pooling import evaluate
from .common import write_json
from .finetune import reserve_run, result_row, snapshot_sources
from .neighbor_vote import leading_pair
from .train import append_result
from .uncertainty_vote import RUN_ID as REFERENCE


RUN_ID = 'E072-top-two-residual-v1'
PENALTIES = (0.05, 0.20, 1.0)
MARGINS = (0.05, 0.10, 0.15)
FITTING_MARGIN = 0.30


def design(members, control):
    leading, margins = leading_pair(control)
    rows = np.arange(len(control))
    leader, runner = leading.T
    scores = np.log(np.maximum(control, 1e-12))
    baseline = scores[rows, runner]-scores[rows, leader]
    member_scores = np.log(np.maximum(members, 1e-12))
    residual = member_scores[:, rows, runner]-member_scores[:, rows, leader]-baseline[None, :]
    features = np.column_stack((np.ones(len(control)), np.clip(residual.T, -3, 3)))
    return leading, margins, baseline, features


def fit(features, baseline, labels, penalty):
    def objective(coefficients):
        score = baseline+features @ coefficients
        loss = (np.logaddexp(0., score)-labels*score).mean()+0.5*penalty*(coefficients @ coefficients)
        gradient = features.T @ (expit(score)-labels)/len(labels)+penalty*coefficients
        return loss, gradient

    result = minimize(objective, np.zeros(features.shape[1]), method='L-BFGS-B', jac=True,
                      options={'ftol': 1e-12, 'gtol': 1e-9})
    if not result.success:
        raise ValueError(f'Top-two residual fit failed: {result.message}')
    return result.x


def apply(members, control, rule, coefficients):
    leading, gaps, baseline, features = design(members, control)
    swap = np.flatnonzero((gaps > 0) & (gaps <= rule['margin']) & (baseline+features @ coefficients > 0))
    candidate = control.copy()
    candidate[swap[:, None], leading[swap]] = control[swap[:, None], leading[swap, ::-1]]
    return candidate


def lock(output, members, control, targets, fold_ids, _base_rule):
    leading, gaps, offset, features = design(members, control)
    seen = (leading == targets[:, None]).any(1) & (gaps <= FITTING_MARGIN)
    labels = leading[:, 1] == targets
    folds = [fold_ids == fold for fold in np.unique(fold_ids)]
    candidates = []
    for penalty in PENALTIES:
        correction = np.empty(len(targets), dtype=float)
        for heldout in folds:
            training = seen & ~heldout
            coefs = fit(features[training], offset[training], labels[training], penalty)
            correction[heldout] = features[heldout] @ coefs
        for margin in MARGINS:
            swap = (gaps > 0) & (gaps <= margin) & (offset+correction > 0)
            delta = ((leading[:, 1] == targets).astype(int)-(leading[:, 0] == targets))*swap
            gains = [int(delta[heldout].sum()) for heldout in folds]
            candidates.append({'penalty': penalty, 'margin': margin, 'correct_gain': sum(gains), 'fold_gains': gains,
                               'positive_folds': sum(gain > 0 for gain in gains), 'changed': int(swap.sum()),
                               'fixed': int((delta == 1).sum()), 'regressed': int((delta == -1).sum())})
    candidates.sort(key=lambda row: (-row['correct_gain'], row['changed'], row['margin'], -row['penalty']))
    winner = next((row for row in candidates if row['correct_gain'] > 0 and row['positive_folds'] >= 2), None)
    selection = {'selected': winner, 'candidates': candidates, 'fitting_eligible': int(seen.sum())}
    if winner is None:
        return selection, None
    coefficients = fit(features[seen], offset[seen], labels[seen], winner['penalty'])
    write_json(output/'coefficients.json', coefficients.tolist())
    return selection, lambda raw, baseline: apply(raw, baseline, winner, coefficients)


def main():
    start = time.perf_counter()
    output, provenance = reserve_run(RUN_ID)
    row = result_row(RUN_ID, 'Codex', provenance, 'top_two_residual', REFERENCE, 'D-E072')
    row.update(hypothesis='Vote log-odds residuals resolve close top-two predictions', reference_run=REFERENCE)
    completion = {'status': 'failed'}
    try:
        snapshot_sources(output)
        write_json(output/'config.json', {'reference': REFERENCE, 'penalties': PENALTIES, 'margins': MARGINS,
                   'fitting_margin': FITTING_MARGIN, 'minimum_validation_gain': 3})
        with threadpool_limits(limits=2):
            metrics = evaluate(output, lock)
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
