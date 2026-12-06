"""Audit E047 development predictions and build a private fitting-image sample."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .category_voting import checked_manifest
from .common import sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays


def summarize(probabilities, labels, names, classes, folds):
    scores = probabilities.mean(0)
    best_two = np.argsort(-scores, axis=1, kind='stable')[:, :2]
    voted = scores.argmax(1)
    members = probabilities.argmax(2)
    wrong = voted != labels
    right_members = members == labels
    recoverable = right_members.any(0)
    pairs = Counter(zip(labels[wrong], voted[wrong]))
    wrong_pairs = []
    for (actual, predicted), count in pairs.most_common():
        mask = (labels == actual) & (voted == predicted)
        wrong_pairs.append({'actual': classes[actual], 'voted': classes[predicted], 'errors': count,
                            'at_least_one_member_right': int((mask & recoverable).sum()),
                            'member_corrections': dict(zip(names, right_members[:, mask].sum(1).tolist())),
                            'errors_by_fold': [int((mask & fold).sum()) for fold in folds]})
    candidates = []
    candidate_pairs = sorted({tuple(sorted(pair)) for pair in pairs}) if folds else []
    for a, b in candidate_pairs:
        top_pair = (np.sort(best_two, axis=1) == [a, b]).all(1)
        for name, member in zip(names, members):
            switch = top_pair & (member != voted) & ((member == a) | (member == b))
            gains, harms = switch & wrong & (member == labels), switch & ~wrong
            if not gains.any():
                continue
            candidates.append({'pair': [classes[a], classes[b]], 'member': name,
                               'switches': int(switch.sum()), 'corrects': int(gains.sum()),
                               'breaks': int(harms.sum()), 'outside_pair_switches': int(
                                   (switch & (labels != a) & (labels != b)).sum()),
                               'net': int(gains.sum()-harms.sum()),
                               'net_by_fold': [int((gains & fold).sum()-(harms & fold).sum()) for fold in folds]})
    candidates.sort(key=lambda item: (-item['net'], item['breaks'], -item['corrects'], item['pair'], item['member']))
    metrics = {'examples': len(labels), 'correct': int((~wrong).sum()), 'errors': int(wrong.sum()),
               'recoverable_by_member': int((wrong & recoverable).sum()),
               'all_members_wrong': int((wrong & ~recoverable).sum()),
               'ensemble_correct_with_no_correct_member': int((~wrong & ~recoverable).sum()),
               'truth_in_ensemble_top_two_on_errors': int((wrong & (best_two == labels[:, None]).any(1)).sum()),
               'member_correct_on_ensemble_errors': dict(zip(names, right_members[:, wrong].sum(1).tolist())),
               'directional_confusions': wrong_pairs, 'pair_switch_diagnostics': candidates}
    return metrics, voted, wrong, recoverable


def private_sample(output, root, fit, classes, targets, voted, wrong, recoverable, metrics):
    selected = []
    for pair in metrics['directional_confusions'][:5]:
        mask = (targets == classes.index(pair['actual'])) & (voted == classes.index(pair['voted']))
        selected.extend(int(i) for i in np.flatnonzero(mask)[:2])
    for mask in [wrong & ~recoverable, wrong & recoverable]:
        for index in np.flatnonzero(mask):
            if index not in selected:
                selected.append(int(index))
                break
    sheet = Image.new('RGB', (960, 220 * ((len(selected)+3)//4)), 'white')
    draw = ImageDraw.Draw(sheet)
    entries = []
    for cell, index in enumerate(selected):
        item = fit.iloc[index]
        path = (root / item.file_path).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError('Image path escapes image root')
        x, y = (cell % 4)*240, (cell // 4)*220
        with Image.open(path) as original:
            image = ImageOps.contain(original.convert('RGB'), (232, 164))
        sheet.paste(image, (x+(240-image.width)//2, y))
        expected, predicted = classes[targets[index]], classes[voted[index]]
        draw.text((x+5, y+166), f'{cell+1}. {item.id}\n{expected} -> {predicted}\nMember right: {recoverable[index]}', fill='black')
        entries.append({'cell': cell+1, 'id': item.id, 'actual': expected, 'predicted': predicted,
                        'has_correct_member': bool(recoverable[index])})
    sheet.save(output/'private_fitting_review.jpg', quality=90)
    write_json(output/'private_fitting_review.json', entries)


def audit(source, data, split, output):
    manifest_path = source/'manifest.json'
    manifest = checked_manifest(manifest_path)
    fit, val, classes, metadata = load_training_records(data, split)
    if classes != manifest['classes'] or metadata != manifest['split_metadata']:
        raise ValueError('Shared data differs from E047')
    names = [member['name'] for member in manifest['members']]
    oof_files = [source/f'{name}_fitting_oof_predictions.csv' for name in names]
    fit_ids, fit_y, oof = load_prediction_arrays(oof_files, fit, classes)
    fold_path = source/'fitting_oof_folds.json'
    fold_spec = json.loads(fold_path.read_text())
    folds = [np.isin(fit_ids, fold['heldout_ids']) for fold in fold_spec]
    for fold in fold_spec:
        held, trained = set(fold['heldout_ids']), set(fold['fitting_ids'])
        if held & trained or held | trained != set(fit_ids):
            raise ValueError('Invalid fitting fold membership')
    if not (np.sum(folds, axis=0) == 1).all():
        raise ValueError('Fitting fold coverage differs')
    verified = source/'full-image-recheck'
    archive, proof = verified/'member_probabilities.npz', verified/'verification.json'
    if sha256(archive) != json.loads(proof.read_text())['member_probabilities_sha256']:
        raise ValueError('Validation member probabilities changed')
    equal_csv = verified/'equal/val_predictions.csv'
    val_ids, val_y, equal = load_prediction_arrays([equal_csv], val, classes)
    with np.load(archive) as saved:
        if (saved['ids'].tolist() != val_ids or saved['classes'].tolist() != classes or
                saved['checkpoint_sha256'].tolist() != [m['checkpoint_sha256'] for m in manifest['members']]):
            raise ValueError('Validation member order/provenance differs')
        validation = saved['probabilities']
    np.testing.assert_allclose(validation.mean(0), equal[0], atol=1e-7, rtol=0)
    if (validation.mean(0).argmax(1) == val_y).sum() != 968:
        raise ValueError('Validation does not reproduce E047')
    fitting, voted, wrong, recoverable = summarize(np.asarray(oof), fit_y, names, classes, folds)
    validation_metrics, *_ = summarize(validation, val_y, names, classes, [])
    # Candidate exploration belongs to the fitting folds. Validation reports only recurring errors.
    validation_metrics.pop('pair_switch_diagnostics')
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'audit.json', {'fitting_oof': fitting, 'validation_descriptive': validation_metrics,
               'scope': 'Historical development predictions only. Pair switches are exploratory on fitting OOF.',
               'inputs_sha256': {str(p): sha256(p) for p in [manifest_path, proof, archive, fold_path, equal_csv, *oof_files]}})
    private_sample(output, data/'images', fit, classes, fit_y, voted, wrong, recoverable, fitting)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--split', type=Path, default=Path('splits'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.source, args.data, args.split, args.output)
