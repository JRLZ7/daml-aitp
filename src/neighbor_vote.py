"""Compare a dual-encoder neighbor override with the fixed E062 vote."""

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
from .regularization import paired_comparison
from .seven_member_vote import compare, read
from .train import append_result
from .uncertainty_vote import MEMBERS, RUN_ID as REFERENCE, combine


RUN_ID = 'E063-dual-encoder-neighbors-v1'
MARGINS = (0.025, 0.05, 0.10)
NEIGHBORHOODS = ((5, 4), (7, 6))
MINIMUM_GAIN = 4


def leading_pair(scores):
    leaders = np.argsort(-scores, axis=1, kind='stable')[:, :2]
    top_scores = np.take_along_axis(scores, leaders, axis=1)
    return leaders, top_scores[:, 0]-top_scores[:, 1]


def neighbor_matches(references, queries, labels, runners):
    """Return whether each nearest reference has the proposed runner-up label."""
    if len(references) != 2 or len(queries) != 2:
        raise ValueError('Expected ConvNeXt V2 Large and MaxViT XL feature blocks')
    k = max(count for count, _ in NEIGHBORHOODS)
    if len(labels) < k or any(len(values) != len(labels) for values in references):
        raise ValueError('Reference features and labels do not align')
    matches = []
    for reference, query in zip(references, queries):
        similarity = query @ reference.T
        nearest = np.argsort(-similarity, axis=1, kind='stable')[:, :k]
        matches.append(labels[nearest] == runners[:, None])
    return np.stack(matches)


def qualifies(margin, matches, rule):
    return ((margin > 0) & (margin <= rule['margin']) &
            (matches[:, :, :rule['neighbors']].sum(2) >= rule['votes']).all(0))


def select(six, extra, targets, fold_ids, counts, features, base_rule):
    leaders, gap = leading_pair(combine(six, extra, base_rule)[0])
    features = [normalized_features([block]).numpy() for block in features]
    folds = [fold_ids == row['fold'] for row in counts]
    matches = np.zeros((2, len(targets), max(count for count, _ in NEIGHBORHOODS)), dtype=bool)
    for heldout in folds:
        queries = heldout & (gap > 0) & (gap <= max(MARGINS))
        matches[:, queries] = neighbor_matches([block[~heldout] for block in features],
                                               [block[queries] for block in features],
                                               targets[~heldout], leaders[queries, 1])
    before = leaders[:, 0] == targets
    fixed_if_changed = (leaders[:, 1] == targets).astype(int) - before
    candidates = []
    for margin, (neighbors, votes) in itertools.product(MARGINS, NEIGHBORHOODS):
        rule = {'margin': margin, 'neighbors': neighbors, 'votes': votes}
        change = qualifies(gap, matches, rule)
        delta = fixed_if_changed * change
        fold_gains = [int(delta[heldout].sum()) for heldout in folds]
        candidates.append({**rule, 'fold_gains': fold_gains, 'correct_gain': sum(fold_gains),
                           'positive_folds': sum(gain > 0 for gain in fold_gains),
                           'changed': int(change.sum()), 'fixed': int((delta == 1).sum()),
                           'regressed': int((delta == -1).sum())})
    candidates.sort(key=lambda item: (-item['correct_gain'], item['changed'], item['margin'], item['neighbors']))
    selected = next((item for item in candidates if item['correct_gain'] > 0 and item['positive_folds'] >= 2), None)
    return {'selected': selected, 'candidates': candidates,
            'baseline_fitting_correct': [int(before[heldout].sum()) for heldout in folds],
            'queries_per_fold': [int(((gap > 0) & (gap <= max(MARGINS)) & heldout).sum()) for heldout in folds]}


def apply_rule(scores, reference, query, fitting_targets, rule):
    leaders, gaps = leading_pair(scores)
    eligible = np.flatnonzero((gaps > 0) & (gaps <= rule['margin']))
    matches = neighbor_matches(reference, [block[eligible] for block in query], fitting_targets, leaders[eligible, 1])
    changes = eligible[qualifies(gaps[eligible], matches, rule)]
    candidate = scores.copy()
    # Swap the two scores so the saved probabilities keep their original mass.
    candidate[changes[:, None], leaders[changes]] = scores[changes[:, None], leaders[changes, ::-1]]
    return candidate, len(eligible), len(changes)


def evaluate(output):
    control_dir = repo_path('outputs')/REFERENCE
    base = read(control_dir/'metrics.json')
    base_rule = read(control_dir/'selection.json')['selected']
    if not base['gate_met'] or base_rule is None or base_rule != base['selected']:
        raise ValueError('Missing the passing E062 control rule')

    def lock(six, extra, targets, fold_ids, counts, features):
        selection = select(six, extra, targets, fold_ids, counts, features, base_rule)
        expected = [row['seven_correct']+gain for row, gain in zip(counts, base_rule['fold_deltas'], strict=True)]
        if selection['baseline_fitting_correct'] != expected:
            raise ValueError('Fitting votes do not reproduce E062')
        write_json(output/'selection.json', selection)

    parity = output/'equal_vote_recheck'
    parity.mkdir()
    compare(parity, MEMBERS, fitting_selector=lock)
    rule = read(output/'selection.json')['selected']
    source = load_config(repo_path('configs/e047_final_refit.yaml'))
    fit, val, classes, metadata = load_training_records(repo_path(source['data_directory']), repo_path(source['split_directory']))
    paths = [repo_path('outputs/E053-large-six-member-equal-v1/val_predictions.csv'),
             repo_path('outputs')/MEMBERS[1][1]/'val_predictions.csv', control_dir/'val_predictions.csv']
    hashes = {str(path): sha256(path) for path in [*paths, control_dir/'selection.json', control_dir/'metrics.json']}
    ids, targets, (six, extra, scores) = load_prediction_arrays(paths, val, classes)
    expected = combine(six, extra, base_rule)[0]
    np.testing.assert_allclose(scores, expected, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(scores.argmax(1), expected.argmax(1))
    if int((scores.argmax(1) == targets).sum()) != base['correct']:
        raise ValueError('Validation votes do not reproduce E062')
    active = changed = 0
    if rule is not None:
        pinned = read(parity/'input_sha256.json')
        references, queries = [], []
        for config, _ in MEMBERS:
            _, (training, validation), inputs = load_component(load_config(repo_path(config))['component'],
                                                              fit, val, classes, metadata)
            if any(pinned.get(path) != digest for path, digest in inputs.items()):
                raise ValueError('Neighbor feature cache changed since fitting-rule selection')
            hashes.update(inputs)
            references.append(normalized_features([training]).numpy())
            queries.append(normalized_features([validation]).numpy())
        fitting_targets = np.asarray([classes.index(label) for label in fit['label']])
        scores, active, changed = apply_rule(scores, references, queries, fitting_targets, rule)
    metrics = save_validation(output, ids, targets, scores, classes)
    paired = paired_comparison(pd.read_csv(paths[-1], dtype={'id': str}),
                               pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    if changed != paired['prediction_disagreements']:
        raise ValueError('Neighbor decision changes differ from the paired scoring results')
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    gain = metrics['correct'] - base['correct']
    return {**metrics, 'baseline_correct': base['correct'], 'correct_gain': gain, 'selected': rule,
            'active': active, 'changed': changed, 'paired': paired,
            'gate_met': rule is not None and gain >= MINIMUM_GAIN}


def main():
    started = time.perf_counter()
    output, provenance = reserve_run(RUN_ID)
    row = result_row(RUN_ID, 'Codex', provenance, 'dual_encoder_neighbor_override', REFERENCE, 'D-E063')
    row.update(hypothesis='Agreement of two labeled neighborhoods resolves ambiguous ensemble votes', reference_run=REFERENCE)
    completion = {'status': 'failed'}
    try:
        torch.set_num_threads(4)
        snapshot_sources(output)
        write_json(output/'config.json', {'reference': REFERENCE, 'members': MEMBERS, 'margins': MARGINS,
                   'neighborhoods': NEIGHBORHOODS, 'minimum_validation_gain': MINIMUM_GAIN})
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
