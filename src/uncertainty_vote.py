"""Evaluate a fitting-selected, margin-gated MaxViT XL vote."""

import argparse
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
from .final_refit import check_hashes, check_probabilities
from .finetune import reserve_run, result_row, snapshot_sources
from .regularization import paired_comparison
from .seven_member_vote import RUNS, compare, read
from .train import append_result


RUN_ID = 'E062-maxvit-xl-uncertainty-v1'
EXPORT_ID = 'S010-maxvit-xl-uncertainty-v1'
DESTINATION = 'submissions/final/E047_MaxViT_XL_uncertainty_S010.csv'
REFERENCE = 'E061-maxvit-xl-seven-member-v1'
MEMBERS = [RUNS[0], ('configs/maxvit_xl_svm.yaml', 'E060-maxvit-xl-svm-v1')]
MARGINS = (0.05, 0.10, 0.20)
WEIGHTS = (0.20, 0.25, 1/3)
MINIMUM_GAIN = 3


def combine(six, extra, rule):
    equal = (6*six + extra)/7
    active = np.zeros(len(six), dtype=bool)
    if rule is not None:
        top_two = np.partition(six, -2, axis=1)[:, -2:]
        active = (top_two[:, 1] - top_two[:, 0]) <= rule['margin']
        weight = rule['weight']
        equal[active] = (1-weight)*six[active] + weight*extra[active]
    return equal, active


def select(six, extra, targets, fold_ids, counts, reference):
    if counts != reference['fitting_folds']:
        raise ValueError('Fitting equal vote does not reproduce E061')
    baseline = combine(six, extra, None)[0].argmax(1)
    folds = [fold_ids == row['fold'] for row in counts]
    if [int((baseline[fold] == targets[fold]).sum()) for fold in folds] != [
            row['seven_correct'] for row in counts]:
        raise ValueError('Fitting predictions do not reproduce equal-vote counts')
    candidates = []
    for margin, weight in itertools.product(MARGINS, WEIGHTS):
        rule = {'margin': margin, 'weight': weight}
        scores, active = combine(six, extra, rule)
        predicted = scores.argmax(1)
        delta = (predicted == targets).astype(int) - (baseline == targets)
        fold_deltas = [int(delta[fold].sum()) for fold in folds]
        candidates.append({**rule, 'fold_deltas': fold_deltas, 'correct_gain': sum(fold_deltas),
                           'positive_folds': sum(item > 0 for item in fold_deltas),
                           'active': int(active.sum()), 'changed': int((predicted != baseline).sum())})
    candidates.sort(key=lambda row: (-row['correct_gain'], row['changed'], row['margin'], row['weight']))
    selected = next((row for row in candidates if row['correct_gain'] > 0 and row['positive_folds'] >= 2), None)
    return {'selected': selected, 'candidates': candidates, 'equal_fitting_folds': counts}


def evaluate(output):
    reference_dir = repo_path('outputs')/REFERENCE
    reference = read(reference_dir/'metrics.json')

    def select_before_validation(six, extra, targets, fold_ids, counts, _training_features):
        write_json(output/'selection.json', select(six, extra, targets, fold_ids, counts, reference))

    parity_dir = output/'equal_vote_recheck'
    parity_dir.mkdir()
    compare(parity_dir, MEMBERS, fitting_selector=select_before_validation)
    selection = read(output/'selection.json')
    source = load_config(repo_path('configs/e047_final_refit.yaml'))
    _, val, classes, _ = load_training_records(repo_path(source['data_directory']), repo_path(source['split_directory']))
    paths = [repo_path('outputs/E053-large-six-member-equal-v1/val_predictions.csv'),
             repo_path('outputs')/MEMBERS[1][1]/'val_predictions.csv',
             reference_dir/'val_predictions.csv', parity_dir/'val_predictions.csv']
    ids, targets, (six, extra, stored_equal, rechecked_equal) = load_prediction_arrays(paths, val, classes)
    np.testing.assert_allclose(stored_equal, rechecked_equal, atol=1e-12, rtol=0)
    baseline = combine(six, extra, None)[0]
    np.testing.assert_allclose(stored_equal, baseline, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(stored_equal.argmax(1), baseline.argmax(1))
    if (baseline.argmax(1) == targets).sum() != reference['correct']:
        raise ValueError('Validation equal vote does not reproduce E061')
    scores, active = combine(six, extra, selection['selected'])
    metrics = save_validation(output, ids, targets, scores, classes)
    paired = paired_comparison(pd.read_csv(paths[2], dtype={'id': str}),
                               pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    gain = metrics['correct'] - reference['correct']
    return {**metrics, 'baseline_correct': reference['correct'], 'correct_gain': gain,
            'selected': selection['selected'], 'active': int(active.sum()), 'paired': paired,
            'gate_met': selection['selected'] is not None and gain >= MINIMUM_GAIN}


def export_cached(output):
    development = repo_path('outputs')/RUN_ID
    rule = read(development/'selection.json')['selected']
    metrics = read(development/'completion.json')
    if (rule is None or rule != metrics['selected'] or not metrics['gate_met'] or
            metrics['status'] != 'completed' or metrics['correct_gain'] < MINIMUM_GAIN):
        raise ValueError('Expected a completed, passing uncertainty rule')
    prior = repo_path('outputs/S009-maxvit-xl-seven-member-v1')
    verified = read(prior/'verification.json')
    if not verified['independent_equal_vote_check_passed'] or not verified['sample_order_and_labels_verified']:
        raise ValueError('S009 verification is missing')
    source = load_config(repo_path('configs/e047_final_refit.yaml'))
    data = repo_path(source['data_directory'])
    archive_path, prior_csv = prior/'member_probabilities.npz', repo_path(verified['csv'])
    test_path, sample_path, class_path = [data/name for name in ('test.csv', 'sample_submission.csv', 'classes.csv')]
    prior_inputs = {repo_path(path).resolve(): digest for path, digest in read(prior/'input_sha256.json').items()}
    hashes = {str(path): prior_inputs[path.resolve()] for path in (test_path, sample_path, class_path)}
    hashes.update({str(archive_path): verified['member_probabilities_sha256'], str(prior_csv): verified['csv_sha256']})
    check_hashes(hashes)
    test_ids = pd.read_csv(test_path, dtype=str)['id']
    sample = pd.read_csv(sample_path, dtype=str)
    classes = pd.read_csv(class_path, dtype=str)['label'].tolist()
    if (list(sample.columns) != ['id', 'label'] or len(test_ids) != 1340 or
            not test_ids.is_unique or not sample.id.is_unique or set(sample.id) != set(test_ids)):
        raise ValueError('Test IDs or official sample order are invalid')
    with np.load(archive_path, allow_pickle=False) as archive:
        if archive['ids'].tolist() != test_ids.tolist() or archive['classes'].tolist() != classes:
            raise ValueError('S009 member probability order differs')
        members = archive['probabilities']
    if members.shape != (7, len(test_ids), len(classes)):
        raise ValueError('Expected seven cached member arrays')
    for member in members:
        check_probabilities(member, len(test_ids), len(classes))

    def in_sample_order(scores):
        labels = pd.Series(np.asarray(classes)[scores.argmax(1)], index=test_ids)
        return pd.DataFrame({'id': sample.id, 'label': sample.id.map(labels)})

    prior_labels = pd.read_csv(prior_csv, dtype=str)
    pd.testing.assert_frame_equal(prior_labels, in_sample_order(members.mean(0)))
    scores, active = combine(members[:6].mean(0), members[6], rule)
    check_probabilities(scores, len(test_ids), len(classes))
    destination = repo_path(DESTINATION)
    csv = in_sample_order(scores)
    if csv.isna().any().any() or not csv.label.isin(classes).all():
        raise ValueError('Unexpected missing or invalid submission labels')
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    csv.to_csv(destination, index=False, mode='x')
    pd.testing.assert_frame_equal(csv, pd.read_csv(destination, dtype=str))
    return {'csv': DESTINATION, 'csv_sha256': sha256(destination), 'rows': len(csv),
            'increased_weight_rows': int(active.sum()), 'rule': rule,
            'differing_labels_vs_s009': int((csv.label != prior_labels.label).sum()),
            's009_csv_sha256': sha256(prior_csv), 'test_accuracy': None, 'uploaded': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', action='store_true', help='Apply the passing rule to cached S009 votes')
    args = parser.parse_args()
    started = time.perf_counter()
    run_id = EXPORT_ID if args.export else RUN_ID
    output, provenance = reserve_run(run_id)
    reference = RUN_ID if args.export else REFERENCE
    architecture = 'margin_gated_export' if args.export else 'margin_gated_voting'
    row = result_row(run_id, 'Codex', provenance, architecture, reference, 'D-E062')
    row.update(hypothesis='Extra MaxViT XL weight on uncertain images improves the equal vote', reference_run=reference)
    completion = {'status': 'failed'}
    try:
        snapshot_sources(output)
        if args.export:
            write_json(output/'config.json', {'reference': RUN_ID, 'source': 'S009', 'output': DESTINATION})
            metrics = export_cached(output)
            write_json(output/'verification.json', metrics)
        else:
            torch.set_num_threads(4)
            write_json(output/'config.json', {'members': MEMBERS, 'reference': REFERENCE,
                       'margins': MARGINS, 'weights': WEIGHTS, 'minimum_validation_gain': MINIMUM_GAIN})
            with threadpool_limits(limits=4):
                metrics = evaluate(output)
            write_json(output/'metrics.json', metrics)
            row.update(val_accuracy=metrics['val_accuracy'], val_examples=metrics['val_examples'])
        row['status'] = 'completed'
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
