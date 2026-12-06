"""Evaluate an auditorium, concert hall, and movie theater specialist."""

import argparse
import itertools
import json
import time
import traceback

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch

from .common import load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .final_refit import check_hashes
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import align_batch, load_component, normalized_features
from .kernel_fusion import RUN_ID as KERNEL_SOURCE, VIT_CONFIG
from .member_pooling import RUN_ID as MEMBER_ARCHIVE, base_weights
from .neighbor_vote import leading_pair
from .regularization import paired_comparison
from .seven_member_vote import read
from .spatial_pooling import RUN_ID as SPATIAL_RUN
from .train import append_result
from .uncertainty_vote import MEMBERS, RUN_ID as REFERENCE


RUN_ID = 'E075-venue-specialist-v1'
GROUP_RUN_ID = 'E076-disjoint-specialists-v1'
PAIR_RUN_ID = 'E077-venue-pair-specialists-v1'
EXPANSION_RUN_ID = 'E081-focused-pair-expansion-v1'
SPATIAL_EXPANSION_RUN_ID = 'E095-spatial-pair-expansion-v1'
LABELS = ('auditorium', 'concert_hall', 'movietheater')
OTHER_GROUPS = (('bookstore', 'library'), ('bakery', 'deli', 'grocerystore'),
                ('classroom', 'kindergarden'), ('bar', 'restaurant'))
EXTRA_PAIRS = (('bookstore', 'library'), ('bakery', 'deli'), ('deli', 'grocerystore'),
               ('classroom', 'kindergarden'), ('bar', 'restaurant'), ('airport_inside', 'subway'))
EXTRA_MINIMUM_GAIN = 2
MARGINS = (0.20, None)
WEIGHTS = (0.25, 0.50, 0.75)
MINIMUM_GAIN = 3
C = 1.0


def train_specialist(values, targets, labels):
    selected = np.isin(targets, labels)
    model = LogisticRegression(C=C, max_iter=500).fit(values[selected], targets[selected])
    if not np.array_equal(model.classes_, labels):
        raise ValueError('A venue class is missing from the specialist fitting rows')
    return model


def route(scores, labels, margin):
    leading, gaps = leading_pair(scores)
    eligible = np.isin(leading, labels).all(1)
    if margin is not None:
        eligible &= gaps <= margin
    return eligible


def blend(scores, specialist, labels, rule):
    routed = route(scores, labels, rule['margin'])
    result = scores.copy()
    baseline = scores[np.ix_(routed, labels)]
    alpha = rule['weight']
    result[np.ix_(routed, labels)] = (1-alpha)*baseline + alpha*baseline.sum(1, keepdims=True)*specialist[routed]
    return result, int(routed.sum())


def select(control, specialist, targets, fold_ids, labels, weights=WEIGHTS, minimum_gain=MINIMUM_GAIN):
    old = control.argmax(1)
    folds = [fold_ids == index for index in np.unique(fold_ids)]
    candidates = []
    for margin, weight in itertools.product(MARGINS, weights):
        rule = {'margin': margin, 'weight': weight}
        scores, routed = blend(control, specialist, labels, rule)
        predicted = scores.argmax(1)
        delta = (predicted == targets).astype(int)-(old == targets)
        gains = [int(delta[fold].sum()) for fold in folds]
        candidates.append({**rule, 'correct_gain': sum(gains), 'fold_gains': gains,
                           'positive_folds': sum(gain > 0 for gain in gains), 'routed': routed,
                           'changed': int((predicted != old).sum()), 'fixed': int((delta == 1).sum()),
                           'regressed': int((delta == -1).sum())})
    candidates.sort(key=lambda row: (-row['correct_gain'], row['changed'],
                                     float('inf') if row['margin'] is None else row['margin'], row['weight']))
    winner = next((rule for rule in candidates if rule['correct_gain'] >= minimum_gain and rule['positive_folds'] >= 2), None)
    return {'selected': winner, 'candidates': candidates}


def fitting_specialist(values, targets, folds, label_ids):
    oof = np.empty((len(targets), len(label_ids)))
    for fold in np.unique(folds):
        heldout = folds == fold
        model = train_specialist(values[~heldout], targets[~heldout], label_ids)
        oof[heldout] = model.predict_proba(values[heldout])
    return oof


def apply_pairs(control, pairs, weight):
    candidate = control.copy()
    for ids, novel in pairs:
        mask = route(control, ids, None)
        scores, _ = blend(control, novel, ids, {'margin': None, 'weight': weight})
        candidate[mask] = scores[mask]
    return candidate


def choose_pair_rule(control, venue, pair_predictions, targets, folds):
    before = venue.argmax(1)
    candidates = []
    for weight in (0.50, 0.75, 1.0):
        predicted = apply_pairs(control, pair_predictions, weight).argmax(1)
        delta = (predicted == targets).astype(int)-(before == targets)
        gains = [int(delta[folds == fold].sum()) for fold in np.unique(folds)]
        candidates.append({'weight': weight, 'margin': None, 'correct_gain_vs_venue': sum(gains),
                           'fold_gains': gains, 'positive_folds': sum(gain > 0 for gain in gains),
                           'changed': int((predicted != before).sum())})
    candidates.sort(key=lambda row: (-row['correct_gain_vs_venue'], row['changed'], row['weight']))
    best = next((row for row in candidates if row['correct_gain_vs_venue'] >= 2 and row['positive_folds'] >= 2), None)
    return {'selected': best, 'candidates': candidates}


def select_extra_pairs(control, train_values, targets, folds, classes, weight):
    reports, selected = [], []
    before = control.argmax(1)
    for labels in EXTRA_PAIRS:
        ids = np.sort([classes.index(label) for label in labels])
        novel = fitting_specialist(train_values, targets, folds, ids)
        scores, routed = blend(control, novel, ids, {'margin': None, 'weight': weight})
        predicted = scores.argmax(1)
        delta = (predicted == targets).astype(int)-(before == targets)
        gains = [int(delta[folds == fold].sum()) for fold in np.unique(folds)]
        accepted = sum(gains) >= EXTRA_MINIMUM_GAIN and sum(gain > 0 for gain in gains) >= 2
        reports.append({'labels': list(labels), 'correct_gain': sum(gains), 'fold_gains': gains,
                        'routed': routed, 'changed': int((before != predicted).sum()), 'accepted': accepted})
        if accepted:
            selected.append(ids)
    return reports, selected


def spatial_blocks(fit, val, classes, metadata, original, hashes):
    root = repo_path('outputs')/SPATIAL_RUN
    checkpoint = repo_path(load_config(repo_path(MEMBERS[0][0]))['component']['checkpoint'])
    result = []
    for name, records, global_features in zip(('train', 'validation'), (fit, val), original, strict=True):
        path = root/f'{name}_features.pt'
        digest = sha256(path)
        cached = torch.load(path, map_location='cpu', weights_only=True)
        if (cached['classes'] != classes or cached['split_metadata'] != metadata or cached['grid'] != 2 or
                cached['encoder_checkpoint_sha256'] != hashes[str(checkpoint)]):
            raise ValueError('Spatial feature provenance differs from E058')
        values = align_batch(cached['batch'], records, classes)
        blocks = values.split(global_features.shape[1], dim=1)
        if len(blocks) != 5 or any(block.shape != global_features.shape for block in blocks):
            raise ValueError('Expected four local feature blocks and their global feature block')
        torch.testing.assert_close(blocks[0], global_features, atol=0, rtol=0)
        hashes[str(path)] = digest
        result.append(normalized_features(list(blocks[1:])).numpy()/2)
    return result


def evaluate(output, extended=False, pairwise=False, expand=False, spatial=False):
    source = load_config(repo_path('configs/e047_final_refit.yaml'))
    fit, val, classes, metadata = load_training_records(repo_path(source['data_directory']), repo_path(source['split_directory']))
    label_ids = np.sort([classes.index(label) for label in LABELS])
    pinned = read(repo_path('outputs')/KERNEL_SOURCE/'input_sha256.json')
    features, validation, hashes = [], [], {}
    member_configs = [config for config, _ in MEMBERS] + [VIT_CONFIG]
    for config in member_configs:
        _, (train, valid), inputs = load_component(load_config(repo_path(config))['component'], fit, val, classes, metadata)
        if any(pinned.get(path) != digest for path, digest in inputs.items()):
            raise ValueError('Specialist feature source differs from the checked E064 inputs')
        hashes.update(inputs)
        features.append(train)
        validation.append(valid)
    train_values = normalized_features(features).numpy()
    extra_training = train_values
    if spatial:
        local_fit, local_val = spatial_blocks(fit, val, classes, metadata, (features[0], validation[0]), hashes)
        extra_training = np.concatenate([train_values, local_fit], axis=1)
    base_dir = repo_path('outputs')/REFERENCE
    base_metrics = read(base_dir/'metrics.json')
    base_selection = read(base_dir/'selection.json')
    rule = base_selection['selected']
    if rule is None or rule != base_metrics['selected'] or not base_metrics['gate_met']:
        raise ValueError('Missing passing E062 control')
    archive = repo_path('outputs')/MEMBER_ARCHIVE/'member_fitting_probabilities.npz'
    with np.load(archive, allow_pickle=False) as values:
        members, targets, folds = (values[name] for name in ('probabilities', 'targets', 'folds'))
        if (values['ids'].tolist() != fit.id.tolist() or values['classes'].tolist() != classes or
                targets.tolist() != [classes.index(label) for label in fit['label']]):
            raise ValueError('E066 fitting archive order differs')
    control = base_weights(members, rule)[0]
    before = control.argmax(1) == targets
    expected = [row['seven_correct']+gain for row, gain in zip(base_selection['equal_fitting_folds'], rule['fold_deltas'], strict=True)]
    if [int(before[folds == fold].sum()) for fold in np.unique(folds)] != expected:
        raise ValueError('Specialist fitting baseline differs from E062')
    oof = fitting_specialist(train_values, targets, folds, label_ids)
    selection = select(control, oof, targets, folds, label_ids)
    selection['labels'] = [classes[index] for index in label_ids]
    chosen = [(label_ids, selection['selected'])] if selection['selected'] is not None else []
    pairs = [np.asarray(pair) for pair in itertools.combinations(label_ids, 2)]
    extra_pairs = []
    if pairwise or expand:
        earlier = repo_path('outputs')/RUN_ID/'selection.json'
        if not chosen or selection['selected'] != read(earlier)['selected']:
            raise ValueError('Fixed E075 venue fit does not reproduce selection')
        hashes[str(earlier)] = sha256(earlier)
        venue = blend(control, oof, label_ids, selection['selected'])[0]
        pair_predictions = [(ids, fitting_specialist(train_values, targets, folds, ids)) for ids in pairs]
        selection = choose_pair_rule(control, venue, pair_predictions, targets, folds)
        chosen = []
        if expand:
            fixed_path = repo_path('outputs')/PAIR_RUN_ID/'selection.json'
            fixed = read(fixed_path)['selected']
            if fixed is None or selection['selected'] != fixed:
                raise ValueError('Fixed venue-pair rule does not reproduce E077')
            hashes[str(fixed_path)] = sha256(fixed_path)
            extra, extra_pairs = select_extra_pairs(control, extra_training, targets, folds, classes, fixed['weight'])
            selection['expansion'] = extra
            selection['accepted_pairs'] = [[classes[index] for index in ids] for ids in extra_pairs]
    if extended:
        earlier = repo_path('outputs')/RUN_ID/'selection.json'
        if not chosen or selection['selected'] != read(earlier)['selected']:
            raise ValueError('Venue fitting rule does not reproduce E075')
        hashes[str(earlier)] = sha256(earlier)
        reports = [selection]
        for group in OTHER_GROUPS:
            ids_group = np.sort([classes.index(name) for name in group])
            oof = fitting_specialist(train_values, targets, folds, ids_group)
            report = select(control, oof, targets, folds, ids_group, weights=(0.50, 0.75), minimum_gain=2)
            report['labels'] = [classes[index] for index in ids_group]
            reports.append(report)
            if report['selected'] is not None:
                chosen.append((ids_group, report['selected']))
        selection = {'groups': reports, 'selected': [
            {'labels': [classes[index] for index in group_ids], **selected_rule}
            for group_ids, selected_rule in chosen]}
    write_json(output/'selection.json', selection)

    path = base_dir/'val_predictions.csv'
    ids, val_targets, (control,) = load_prediction_arrays([path], val, classes)
    if int((control.argmax(1) == val_targets).sum()) != base_metrics['correct']:
        raise ValueError('Shared validation baseline differs from E062')
    selected = selection['selected']
    routed, scores = 0, control.copy()
    if chosen:
        val_values = normalized_features(validation).numpy()
        for group_ids, selected_rule in chosen:
            model = train_specialist(train_values, targets, group_ids)
            novel = model.predict_proba(val_values)
            proposal, count = blend(control, novel, group_ids, selected_rule)
            scores[:, group_ids] = proposal[:, group_ids]
            routed += count
    if (pairwise or expand) and selected is not None:
        val_values = normalized_features(validation).numpy()
        pair_predictions = [(ids, train_specialist(train_values, targets, ids).predict_proba(val_values)) for ids in pairs]
        scores = apply_pairs(control, pair_predictions, selected['weight'])
        routed = sum(int(route(control, ids, None).sum()) for ids in pairs)
        if expand:
            venue_path = repo_path('outputs')/PAIR_RUN_ID/'val_predictions.csv'
            _, _, (expected_venue,) = load_prediction_arrays([venue_path], val, classes)
            np.testing.assert_allclose(scores, expected_venue, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(scores.argmax(1), expected_venue.argmax(1))
            extra_values = np.concatenate([val_values, local_val], axis=1) if spatial else val_values
            pair_predictions = [(ids, train_specialist(extra_training, targets, ids).predict_proba(extra_values))
                                for ids in extra_pairs]
            scores = apply_pairs(scores, pair_predictions, selected['weight'])
            routed += sum(int(route(control, ids, None).sum()) for ids in extra_pairs)
            path = venue_path
            base_metrics = read(venue_path.parent/'metrics.json')
    metrics = save_validation(output, ids, val_targets, scores, classes)
    paired = paired_comparison(pd.read_csv(path, dtype={'id': str}), pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    gain = paired['net_correct']
    hashes.update({str(file): sha256(file) for file in (archive, path, base_dir/'selection.json')})
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    minimum = EXTRA_MINIMUM_GAIN if expand else MINIMUM_GAIN
    return {**metrics, 'baseline_correct': base_metrics['correct'], 'correct_gain': gain, 'routed': routed,
            'selected': selected, 'paired': paired, 'gate_met': selected is not None and gain >= minimum}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_mutually_exclusive_group()
    operations.add_argument('--groups', action='store_true')
    operations.add_argument('--pairs', action='store_true')
    operations.add_argument('--expand-pairs', action='store_true')
    operations.add_argument('--spatial-pairs', action='store_true')
    args = parser.parse_args()
    if args.groups:
        run_id, architecture, decision = GROUP_RUN_ID, 'disjoint_venue_specialists', 'D-E076'
    elif args.pairs:
        run_id, architecture, decision = PAIR_RUN_ID, 'venue_pair_specialists', 'D-E077'
    elif args.expand_pairs:
        run_id, architecture, decision = EXPANSION_RUN_ID, 'focused_pair_expansion', 'D-E081'
    elif args.spatial_pairs:
        run_id, architecture, decision = SPATIAL_EXPANSION_RUN_ID, 'spatial_pair_expansion', 'D-E095'
    else:
        run_id, architecture, decision = RUN_ID, 'three_class_venue_specialist', 'D-E075'
    start = time.perf_counter()
    output, provenance = reserve_run(run_id)
    expanded = args.expand_pairs or args.spatial_pairs
    reference = PAIR_RUN_ID if expanded else REFERENCE
    row = result_row(run_id, 'Codex', provenance, architecture, reference, decision)
    row.update(hypothesis='Specialist features resolve recurring class-group errors', reference_run=reference)
    completion = {'status': 'failed'}
    try:
        torch.set_num_threads(2)
        snapshot_sources(output)
        write_json(output/'config.json', {'reference': reference, 'labels': LABELS, 'C': C, 'margins': MARGINS,
                   'weights': WEIGHTS, 'fitting_source': MEMBER_ARCHIVE,
                   'minimum_gain': EXTRA_MINIMUM_GAIN if expanded else MINIMUM_GAIN,
                   'additional_groups': OTHER_GROUPS if args.groups else [], 'pairwise': args.pairs,
                   'expansion_pairs': EXTRA_PAIRS if expanded else [], 'spatial_regions': args.spatial_pairs})
        with threadpool_limits(limits=2):
            metrics = evaluate(output, args.groups, args.pairs, expanded, args.spatial_pairs)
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
