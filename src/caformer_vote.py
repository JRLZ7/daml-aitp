"""Measure a pinned frozen-encoder SVM as a complement to the E062 vote."""

import argparse
import itertools
import json
import time
import traceback

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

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
from .selective_flip import gap
from .seven_member_vote import read
from .train import append_result
from .uncertainty_vote import MEMBERS, RUN_ID as REFERENCE


RUN_ID = 'E071-caformer-complement-v1'
NEW_MEMBER = 'E070-caformer-b36-svm-v1'
CONFIG = 'configs/caformer_b36_svm.yaml'
SWIN_RUN = 'E080-swin-large-complement-v1'
SWIN_MEMBER = 'E079-swin-large-svm-v1'
SWIN_CONFIG = 'configs/swin_large_svm.yaml'
DINO_RUN = 'E089-dino-small-complement-v1'
DINO_MEMBER = 'E088-dino-small-svm-v1'
DINO_CONFIG = 'configs/dino_small_svm.yaml'
WEIGHTS = (0.10, 0.20, 0.30)
MINIMUM_GAIN = 3


def combine(control, members, weights, new, rule):
    if 'replace' in rule:
        index = rule['replace']
        return control+weights[:, index, None]*(new-members[index])
    weight = rule['weight']
    if rule['margin'] is None:
        return (1-weight)*control+weight*new
    routed = gap(control) <= rule['margin']
    scores = control.copy()
    scores[routed] = (1-weight)*control[routed]+weight*new[routed]
    return scores


def select(control, members, weights, candidate, targets, fold_ids, label='caformer'):
    weak = np.argsort((members[:6].argmax(2) == targets).sum(1), kind='stable')[:2]
    rules = [{'weight': weight, 'margin': margin} for margin, weight in itertools.product((None, 0.15), WEIGHTS)]
    rules.extend({'replace': int(index)} for index in weak)
    before = control.argmax(1)
    parts = [fold_ids == fold for fold in np.unique(fold_ids)]
    candidates = []
    for index, rule in enumerate(rules):
        predictions = combine(control, members, weights, candidate, rule).argmax(1)
        delta = (predictions == targets).astype(int)-(before == targets)
        gains = [int(delta[heldout].sum()) for heldout in parts]
        candidates.append({**rule, 'index': index, 'correct_gain': sum(gains), 'fold_gains': gains,
                           'positive_folds': sum(gain > 0 for gain in gains), 'fixed': int((delta == 1).sum()),
                           'regressed': int((delta == -1).sum()), 'changed': int((predictions != before).sum())})
    candidates.sort(key=lambda row: (-row['correct_gain'], row['changed'], row.get('weight', 1/7), row['index']))
    selected = next((row for row in candidates if row['correct_gain'] > 0 and row['positive_folds'] >= 2), None)
    return {'selected': selected, 'candidates': candidates,
            f'{label}_standalone_correct': int((candidate.argmax(1) == targets).sum())}


def evaluate(output, config_path=CONFIG, member_id=NEW_MEMBER, label='caformer'):
    config = load_config(repo_path(config_path))
    fit, val, classes, metadata = load_training_records(repo_path(config['data']['directory']),
                                                        repo_path(config['data']['split_directory']))
    folder = repo_path('outputs')/member_id
    candidate_metrics = read(folder/'metrics.json')
    bundle_path = folder/'best_bundle.joblib'
    check_hashes({str(bundle_path): candidate_metrics['bundle_sha256']})
    bundle = joblib.load(bundle_path)
    _, (train, validation), inputs = load_component(config['component'], fit, val, classes, metadata)
    if any(bundle['input_sha256'].get(path) != digest for path, digest in inputs.items()):
        raise ValueError('Candidate feature cache differs from its fitted SVM')
    base_dir = repo_path('outputs')/REFERENCE
    base_metrics = read(base_dir/'metrics.json')
    base_selection = read(base_dir/'selection.json')
    rule = base_selection['selected']
    if rule is None or rule != base_metrics['selected'] or not base_metrics['gate_met']:
        raise ValueError('E062 control rule did not pass')
    fitting_file = repo_path('outputs')/MEMBER_ARCHIVE/'member_fitting_probabilities.npz'
    with np.load(fitting_file, allow_pickle=False) as archive:
        ids, targets, fold_ids, members = (archive[key] for key in ('ids', 'targets', 'folds', 'probabilities'))
        if (ids.tolist() != fit.id.tolist() or archive['classes'].tolist() != classes or
                targets.tolist() != [classes.index(label) for label in fit['label']]):
            raise ValueError('Seven-member fitting cache differs from the committed split')
    base, weights = base_weights(members, rule)
    folds_path = folder/'fitting_cv_folds.json'
    new_oof = np.empty_like(base)
    covered = np.zeros(len(ids), dtype=bool)
    for fold in read(folds_path):
        heldout = fold_ids == fold['fold']
        if (set(ids[heldout]) != set(fold['heldout_ids']) or set(ids[~heldout]) != set(fold['fitting_ids']) or
                (covered & heldout).any()):
            raise ValueError('Candidate and existing members used different fitting folds')
        svm, _ = fit_svm(bundle, train[~heldout], targets[~heldout], classes, metadata, config['seed'])
        new_oof[heldout] = probabilities(svm, normalized_features([train[heldout]]).double().numpy(), len(classes))
        covered[heldout] = True
    if not covered.all():
        raise ValueError('Incomplete candidate fitting predictions')
    ok = base.argmax(1) == targets
    expected = [row['seven_correct']+gain for row, gain in zip(base_selection['equal_fitting_folds'], rule['fold_deltas'], strict=True)]
    if [int(ok[fold_ids == fold].sum()) for fold in np.unique(fold_ids)] != expected:
        raise ValueError('Fitting control count differs from E062')
    selection = select(base, members, weights, new_oof, targets, fold_ids, label)
    write_json(output/'selection.json', selection)
    np.savez_compressed(output/f'{label}_fitting_probabilities.npz', ids=ids, probabilities=new_oof, folds=fold_ids)

    paths = [repo_path('outputs')/name/'val_predictions.csv' for _, name in MEMBERS] + [base_dir/'val_predictions.csv', folder/'val_predictions.csv']
    ids, targets, (convnext, maxvit, control, novel) = load_prediction_arrays(paths, val, classes)
    base_config = load_config(repo_path('configs/e047_final_refit.yaml'))
    archive_path = repo_path(base_config['source_manifest']).parent/'full-image-recheck/member_probabilities.npz'
    pinned = read(repo_path('outputs')/MEMBER_ARCHIVE/'input_sha256.json')
    check_hashes({str(archive_path): pinned[str(archive_path)]})
    with np.load(archive_path, allow_pickle=False) as archive:
        if archive['ids'].tolist() != ids or archive['classes'].tolist() != classes:
            raise ValueError('Verified member validation order differs')
        val_members = np.concatenate([archive['probabilities'], np.stack([convnext, maxvit])])
    reloaded = probabilities(bundle['classifier'], normalized_features([validation]).double().numpy(), len(classes))
    np.testing.assert_allclose(reloaded, novel, rtol=0, atol=1e-12)
    reproduced, weights = base_weights(val_members, rule)
    np.testing.assert_allclose(reproduced, control, rtol=0, atol=1e-7)
    np.testing.assert_array_equal(reproduced.argmax(1), control.argmax(1))
    selected = selection['selected']
    scores = combine(control, val_members, weights, novel, selected) if selected is not None else control
    metrics = save_validation(output, ids, targets, scores, classes)
    paired = paired_comparison(pd.read_csv(paths[-2], dtype={'id': str}), pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    gain = paired['net_correct']
    if metrics['correct']-gain != base_metrics['correct']:
        raise ValueError('Candidate scoring baseline differs from E062')
    inputs.update({str(path): sha256(path) for path in [*paths, archive_path, fitting_file, bundle_path, folds_path]})
    check_hashes(inputs)
    write_json(output/'input_sha256.json', inputs)
    result = {**metrics, 'baseline_correct': base_metrics['correct'], 'correct_gain': gain, 'selected': selected,
              f'{label}_correct': candidate_metrics['correct'], 'paired': paired,
              'gate_met': selected is not None and gain >= MINIMUM_GAIN}
    if label in ('swin', 'dino'):
        shared_misses = (control.argmax(1) != targets) & np.all(val_members.argmax(2) != targets, axis=0)
        result['shared_misses'] = int(shared_misses.sum())
        result['candidate_correct_on_shared_misses'] = int((shared_misses & (novel.argmax(1) == targets)).sum())
        venue = repo_path('outputs/E077-venue-pair-specialists-v1/val_predictions.csv')
        result['paired_vs_e077'] = paired_comparison(pd.read_csv(venue, dtype={'id': str}),
                                                     pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--swin-large', action='store_true')
    modes.add_argument('--dino-small', action='store_true')
    args = parser.parse_args()
    if args.swin_large:
        run_id, config_path, member, label, decision = SWIN_RUN, SWIN_CONFIG, SWIN_MEMBER, 'swin', 'D-E078'
    elif args.dino_small:
        run_id, config_path, member, label, decision = DINO_RUN, DINO_CONFIG, DINO_MEMBER, 'dino', 'D-E087'
    else:
        run_id, config_path, member, label, decision = RUN_ID, CONFIG, NEW_MEMBER, 'caformer', 'D-E070'
    started = time.perf_counter()
    output, provenance = reserve_run(run_id)
    row = result_row(run_id, 'Codex', provenance, f'{label}_complement', member, decision)
    row.update(reference_run=REFERENCE, hypothesis='The candidate encoder makes complementary predictions on indoor scenes')
    completion = {'status': 'failed'}
    try:
        torch.set_num_threads(4)
        snapshot_sources(output)
        write_json(output/'config.json', {'reference': REFERENCE, 'candidate': member, 'candidate_config': config_path,
                   'weights': WEIGHTS, 'margins': [None, 0.15], 'minimum_gain': MINIMUM_GAIN})
        with threadpool_limits(limits=4):
            metrics = evaluate(output, config_path, member, label)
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
