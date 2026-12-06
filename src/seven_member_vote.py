"""Matched comparison of E053 with a fixed seven-member equal vote."""

import argparse
import json
import time
import traceback

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from .category_voting import checked_manifest
from .classifier_screen import probabilities
from .common import load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .final_refit import check_hashes, fit_svm
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import load_component, normalized_features
from .regularization import paired_comparison
from .train import append_result


RUNS = [('configs/convnextv2_large_svm.yaml', 'E052-convnextv2-large-svm-v1'),
        ('configs/vit_large_svm.yaml', 'E055-vit-large-svm-v1')]
RUN_ID = 'E057-seven-member-equal-v1'


def read(path):
    return json.loads(path.read_text())


def compare(output, runs=RUNS, *, fitting_selector=None, fold_observer=None):
    source = load_config(repo_path('configs/e047_final_refit.yaml'))
    mp = repo_path(source['source_manifest'])
    manifest = checked_manifest(mp)
    fit, val, classes, metadata = load_training_records(repo_path(source['data_directory']),
                                                         repo_path(source['split_directory']))
    if manifest['classes'] != classes or manifest['split_metadata'] != metadata:
        raise ValueError('E047 split or classes differ')
    paths = [mp.parent/f"{m['name']}_fitting_oof_predictions.csv" for m in manifest['members']]
    fold_path = mp.parent/'fitting_oof_folds.json'
    reference = repo_path('outputs/E053-large-six-member-equal-v1')
    hashes = read(reference/'input_sha256.json')
    check_hashes(hashes)
    if not all(str(p) in hashes for p in [fold_path, *paths]):
        raise ValueError('Missing pinned reference input')
    ids, target, arrays = load_prediction_arrays(paths, fit, classes)
    retained_predictions = np.sum(arrays, axis=0)
    folders, features, bundles = [], [], []
    folds = read(fold_path)
    for config_path, run in runs:
        config = load_config(repo_path(config_path))
        folder = repo_path('outputs')/run
        bundle_path = folder/'best_bundle.joblib'
        hashes[str(bundle_path)] = read(folder/'metrics.json')['bundle_sha256']
        check_hashes({str(bundle_path): hashes[str(bundle_path)]})
        if read(folder/'fitting_cv_folds.json') != folds:
            raise ValueError('Fitting fold membership differs')
        bundle = joblib.load(bundle_path)
        _, blocks, inputs = load_component(config['component'], fit, val, classes, metadata)
        if any(bundle['input_sha256'].get(p) != h for p, h in inputs.items()):
            raise ValueError('Frozen-feature hashes differ')
        hashes.update(inputs)
        folders.append(folder)
        features.append(blocks)
        bundles.append(bundle)
    counts = []
    coverage = np.zeros(len(target), dtype=int)
    if fitting_selector is not None:
        six_oof, new_oof = np.empty_like(retained_predictions), np.empty_like(retained_predictions)
        fold_ids = np.empty(len(target), dtype=int)
    for fold in folds:
        training, scoring = set(fold['fitting_ids']), set(fold['heldout_ids'])
        if training & scoring or training | scoring != set(ids):
            raise ValueError('Invalid fitting fold partition')
        a, b = [np.isin(ids, list(part)) for part in [training, scoring]]
        joined = retained_predictions[b].copy()
        fold_counts = []
        fold_models, fold_members = [], []
        for index, (bundle, (train, _)) in enumerate(zip(bundles, features)):
            model, _ = fit_svm(bundle, train[a], target[a], classes, metadata, 42)
            member = probabilities(model, normalized_features([train[b]]).double().numpy(), len(classes))
            if fitting_selector is not None and index == 1:
                six_oof[b], new_oof[b], fold_ids[b] = joined / 6, member, fold['fold']
            if fold_observer is not None:
                fold_models.append(model)
                fold_members.append(member)
            joined += member
            fold_counts.append(int((joined.argmax(1) == target[b]).sum()))
        if fold_observer is not None:
            fold_observer(b, fold_models, fold_members, (joined-fold_members[-1])/6)
        coverage[b] += 1
        counts.append({'fold': fold['fold'], 'examples': int(b.sum()),
                       'six_correct': fold_counts[0], 'seven_correct': fold_counts[1]})
    if not (coverage == 1).all():
        raise ValueError('Fitting predictions do not cover the shared split exactly')
    old = read(reference/'metrics.json')
    if [row['six_correct'] for row in counts] != [row['six_member_correct'] for row in old['fitting_folds']]:
        raise ValueError('Current E053 fitting control does not reproduce the stored result')
    if fitting_selector is not None:
        fitting_selector(six_oof, new_oof, target, fold_ids, counts, [train for train, _ in features])
    six_path, candidate_path = reference/'val_predictions.csv', folders[1]/'val_predictions.csv'
    for p in [six_path, candidate_path]:
        hashes[str(p)] = sha256(p)
    ids, targets, arrays = load_prediction_arrays([six_path, candidate_path], val, classes)
    reloaded = probabilities(bundles[1]['classifier'], normalized_features([features[1][1]]).double().numpy(), len(classes))
    np.testing.assert_allclose(reloaded, arrays[1], rtol=0, atol=1e-12)
    if int((arrays[0].argmax(1) == targets).sum()) != old['correct']:
        raise ValueError('E053 validation control differs')
    candidate_vote = (6*arrays[0]+arrays[1])/7
    metrics = save_validation(output, ids, targets, candidate_vote, classes)
    image_dir = mp.parent/'full-image-recheck'
    member_path = image_dir/'member_probabilities.npz'
    hashes[str(member_path)] = read(image_dir/'verification.json')['member_probabilities_sha256']
    check_hashes({str(member_path): hashes[str(member_path)]})
    _, _, baselines = load_prediction_arrays([image_dir/'equal/val_predictions.csv', folders[0]/'val_predictions.csv'], val, classes)
    np.testing.assert_allclose((5*baselines[0]+baselines[1])/6, arrays[0], atol=1e-12, rtol=0)
    with np.load(member_path) as archive:
        if (archive['ids'].tolist() != ids or archive['classes'].tolist() != classes or
                archive['checkpoint_sha256'].tolist() != [m['checkpoint_sha256'] for m in manifest['members']]):
            raise ValueError('Image-verified member archive order differs')
        members = archive['probabilities']
    np.testing.assert_allclose(members.mean(0), baselines[0], atol=1e-7, rtol=0)
    shared_misses = (arrays[0].argmax(1) != targets) & np.all(
        np.concatenate([members, baselines[1][None]]).argmax(2) != targets, axis=0)
    scores = [row['seven_correct']-row['six_correct'] for row in counts]
    wins = sum(score > 0 for score in scores)
    paired = paired_comparison(pd.read_csv(six_path, dtype={'id': str}),
                               pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    summary = {**metrics, 'fitting_folds': counts, 'fitting_net': sum(scores), 'fitting_wins': wins,
               'shared_validation_misses': int(shared_misses.sum()),
               'candidate_correct_on_shared_misses': int((shared_misses & (arrays[1].argmax(1) == targets)).sum()),
               'vote_correct_on_shared_misses': int((shared_misses & (candidate_vote.argmax(1) == targets)).sum()),
               'paired_vs_e053': paired, 'gate_met': wins >= 2 and sum(scores) > 0 and metrics['correct'] >= 978}
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    write_json(output/'metrics.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maxvit-xl', action='store_true')
    args = parser.parse_args()
    if args.maxvit_xl:
        run_id, decision = 'E061-maxvit-xl-seven-member-v1', 'D-E059'
        runs = [RUNS[0], ('configs/maxvit_xl_svm.yaml', 'E060-maxvit-xl-svm-v1')]
    else:
        run_id, decision, runs = RUN_ID, 'D-E057', RUNS
    output, provenance = reserve_run(run_id)
    row = result_row(run_id, 'Codex', provenance, 'seven_member_equal_voting',
                     'E053 plus ' + runs[1][1], decision)
    row.update(hypothesis='The added encoder corrects different images from E053',
               reference_run='E053-large-six-member-equal-v1')
    started = time.perf_counter()
    completion = {'status': 'failed'}
    try:
        torch.set_num_threads(4)
        snapshot_sources(output)
        write_json(output/'config.json', {'members': runs, 'new_weight': 1/7, 'minimum_validation_correct': 978})
        with threadpool_limits(limits=4):
            metrics = compare(output, runs)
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
