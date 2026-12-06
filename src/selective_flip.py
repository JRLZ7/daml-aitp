"""Test controlled additional image views against the E062 vote."""

import argparse
import itertools
import json
import time
import traceback

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from threadpoolctl import threadpool_limits
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

from .classifier_screen import probabilities
from .common import load_config, repo_path, sha256, write_json
from .context_views import context_transform
from .dataset import SceneDataset, load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .final_refit import check_hashes
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import normalized_features
from .kernel_fusion import RUN_ID as FITTING_SOURCE
from .regularization import paired_comparison
from .seven_member_vote import compare, read
from .timm_models import restore
from .train import append_result, extract_features
from .uncertainty_vote import MEMBERS, RUN_ID as REFERENCE, combine


RUN_ID = 'E065-selective-flip-v1'
CONTEXT_RUN_ID = 'E073-selective-context-v1'
WIDE_RUN_ID = 'E083-wide-frame-v1'
WIDE_ASPECT_THRESHOLD = 1.60
HIGH_RESOLUTION = 384
MARGINS = (0.05, 0.10, 0.15)
VARIANTS = ((1,), (0, 1))
MINIMUM_GAIN = 3
BATCH = 4


def gap(scores):
    top_two = np.partition(scores, -2, axis=1)[:, -2:]
    return top_two[:, 1] - top_two[:, 0]


def frame_transform(transform):
    resize, crop, *remaining = transform.transforms
    if not isinstance(resize, T.Resize) or not isinstance(crop, T.CenterCrop):
        raise ValueError('Full-frame inference requires the published resize and center crop')
    return T.Compose([T.Resize(crop.size, interpolation=resize.interpolation, antialias=resize.antialias), *remaining])


def image_sizes(records, data):
    root = (data/'images').resolve()
    dimensions = []
    for relative in records.file_path:
        path = (root/relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Image metadata path escapes its image directory')
        with Image.open(path) as image:
            dimensions.append(image.size)
    return np.asarray(dimensions)


def wide_images(records, data):
    dimensions = image_sizes(records, data)
    return dimensions.max(1)/dimensions.min(1) >= WIDE_ASPECT_THRESHOLD


def high_resolution_transform(transform):
    resize, crop, *remaining = transform.transforms
    if (not isinstance(resize, T.Resize) or not isinstance(resize.size, int) or
            not isinstance(crop, T.CenterCrop) or crop.size[0] != crop.size[1]):
        raise ValueError('Larger full-resolution view requires an isotropic resize and square center crop')
    scale = HIGH_RESOLUTION / crop.size[0]
    return T.Compose([T.Resize(round(scale*resize.size), interpolation=resize.interpolation, antialias=resize.antialias),
                      T.CenterCrop(HIGH_RESOLUTION), *remaining])


def additional_features(config_path, records, classes, metadata, data, hashes, views):
    checkpoint_path = repo_path(load_config(repo_path(config_path))['component']['checkpoint'])
    check_hashes({str(checkpoint_path): hashes[str(checkpoint_path)]})
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint['classes'] != classes or checkpoint['split_metadata'] != metadata:
        raise ValueError('Additional-view checkpoint provenance differs')
    model, transform, _ = restore(checkpoint, torch.device('cpu'))

    def flip_image(image):
        return transform(image).flip(-1)

    results = []
    for view in views:
        if view == 'frame':
            policy = frame_transform(transform)
        elif view == 'high_resolution':
            policy = high_resolution_transform(transform)
        else:
            policy = flip_image if view == 'flip' else context_transform(transform, view)
        dataset = SceneDataset(records, data/'images', classes, policy)
        values, _, ids = extract_features(model.encoder, DataLoader(dataset, batch_size=BATCH, num_workers=0),
                                          torch.device('cpu'), f'{view} image features')
        if ids != records['id'].tolist():
            raise ValueError('Additional features differ from routed image order')
        results.append(normalized_features([values]).double().numpy())
    return results


def average_views(model, views, indices, classes):
    return np.mean([probabilities(model, features[indices], classes) for features in views], axis=0)


def adjustment(six, center, flipped, control_rule):
    active = gap(six) <= control_rule['margin']
    maxvit = np.where(active, control_rule['weight'], 1/7)
    weights = ((1-maxvit)/6, maxvit)
    return [(other-original)*(weight[:, None]/2)
            for original, other, weight in zip(center, flipped, weights, strict=True)]


def score_views(control, deltas, margin, members, eligible=None):
    routed = gap(control) <= margin
    if eligible is not None:
        routed &= eligible
    scored = control.copy()
    for index in members:
        scored[routed] += deltas[index][routed]
    return scored, int(routed.sum())


def fitting_selection(control, targets, fold_ids, deltas, margins=MARGINS, eligible=None):
    before = control.argmax(1)
    candidates = []
    for margin, members in itertools.product(margins, VARIANTS):
        scores, routed = score_views(control, deltas, margin, members, eligible)
        predicted = scores.argmax(1)
        delta = (predicted == targets).astype(int) - (before == targets)
        gains = [int(delta[fold_ids == fold].sum()) for fold in np.unique(fold_ids)]
        candidates.append({'margin': margin, 'members': members, 'routed': routed,
                           'changed': int((predicted != before).sum()), 'correct_gain': sum(gains),
                           'fixed': int((delta == 1).sum()), 'regressed': int((delta == -1).sum()),
                           'fold_gains': gains, 'positive_folds': sum(gain > 0 for gain in gains)})
    candidates.sort(key=lambda row: (-row['correct_gain'], row['changed'], row['margin'], len(row['members'])))
    selected = next((row for row in candidates if row['correct_gain'] > 0 and row['positive_folds'] >= 2), None)
    return {'selected': selected, 'candidates': candidates}


def record_images(records, data, pinned):
    root = (data/'images').resolve()
    for name in records['file_path']:
        path = (root/name).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Routed image escapes its image directory')
        pinned[str(path)] = sha256(path)


def evaluate(output, views=('flip',), margins=MARGINS, wide=False):
    control_dir = repo_path('outputs')/REFERENCE
    base = read(control_dir/'metrics.json')
    base_rule = read(control_dir/'selection.json')['selected']
    if base_rule is None or base_rule != base['selected'] or not base['gate_met']:
        raise ValueError('Missing verified E062 control rule')
    source = load_config(repo_path('configs/e047_final_refit.yaml'))
    data = repo_path(source['data_directory'])
    fit, val, classes, metadata = load_training_records(data, repo_path(source['split_directory']))
    earlier = repo_path('outputs')/FITTING_SOURCE
    pinned = read(earlier/'input_sha256.json')
    archive_path = earlier/'fitting_probabilities.npz'
    hashes = {str(archive_path): sha256(archive_path)}
    with np.load(archive_path, allow_pickle=False) as stored:
        control, targets, fold_ids = (stored[name] for name in ('baseline', 'targets', 'fold_ids'))
    if (control.shape != (len(fit), len(classes)) or
            targets.tolist() != [classes.index(label) for label in fit['label']]):
        raise ValueError('Stored E062 fitting probabilities differ from the committed fit split')
    route = gap(control) <= max(margins)
    if wide:
        route &= wide_images(fit, data)
    offsets = np.full(len(fit), -1)
    offsets[route] = np.arange(route.sum())
    train_views = [additional_features(config, fit.loc[route], classes, metadata, data, pinned, views) for config, _ in MEMBERS]
    print(f'Extracted {len(views)} additional views per member for {int(route.sum())} fitting rows', flush=True)
    record_images(fit.loc[route], data, hashes)
    deltas = [np.zeros_like(control), np.zeros_like(control)]

    def score_fold(heldout, models, center, six):
        use = route[heldout]
        fitting_rows = np.flatnonzero(heldout)[use]
        if not len(fitting_rows):
            return
        flipped = [average_views(model, features, offsets[fitting_rows], len(classes))
                   for model, features in zip(models, train_views, strict=True)]
        changes = adjustment(six[use], [values[use] for values in center], flipped, base_rule)
        for saved, change in zip(deltas, changes, strict=True):
            saved[fitting_rows] = change

    def lock(six, extra, labels, rebuilt_folds, _counts, _features):
        np.testing.assert_allclose(combine(six, extra, base_rule)[0], control, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(labels, targets)
        np.testing.assert_array_equal(rebuilt_folds, fold_ids)
        write_json(output/'selection.json', fitting_selection(control, labels, rebuilt_folds, deltas, margins, route))

    parity = output/'equal_vote_recheck'
    parity.mkdir()
    compare(parity, MEMBERS, fitting_selector=lock, fold_observer=score_fold)
    selected = read(output/'selection.json')['selected']
    folders = [repo_path('outputs')/name for _, name in MEMBERS]
    paths = [repo_path('outputs/E053-large-six-member-equal-v1/val_predictions.csv'),
             *[folder/'val_predictions.csv' for folder in folders], control_dir/'val_predictions.csv']
    ids, targets, (six, convnext, maxvit, control) = load_prediction_arrays(paths, val, classes)
    np.testing.assert_allclose(combine(six, maxvit, base_rule)[0], control, rtol=0, atol=1e-12)
    candidate, routed = control, 0
    if selected is not None:
        route = gap(control) <= selected['margin']
        if wide:
            route &= wide_images(val, data)
        center = [convnext[route], maxvit[route]]
        flipped = list(center)
        for index in selected['members']:
            bundle_path = folders[index]/'best_bundle.joblib'
            check_hashes({str(bundle_path): read(folders[index]/'metrics.json')['bundle_sha256']})
            bundle = joblib.load(bundle_path)
            features = additional_features(MEMBERS[index][0], val.loc[route], classes, metadata, data, pinned, views)
            flipped[index] = average_views(bundle['classifier'], features, slice(None), len(classes))
        record_images(val.loc[route], data, hashes)
        deltas = [np.zeros_like(control), np.zeros_like(control)]
        for saved, change in zip(deltas, adjustment(six[route], center, flipped, base_rule), strict=True):
            saved[route] = change
        candidate, routed = score_views(control, deltas, selected['margin'], selected['members'], route)
    metrics = save_validation(output, ids, targets, candidate, classes)
    paired = paired_comparison(pd.read_csv(paths[-1], dtype={'id': str}),
                               pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    if metrics['correct']-paired['net_correct'] != base['correct']:
        raise ValueError('Shared validation does not reproduce the E062 baseline')
    hashes.update({str(path): sha256(path) for path in [*paths, control_dir/'selection.json', control_dir/'metrics.json']})
    hashes.update({str(repo_path(load_config(repo_path(config))['component']['checkpoint'])):
                   pinned[str(repo_path(load_config(repo_path(config))['component']['checkpoint']))] for config, _ in MEMBERS})
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    gain = paired['net_correct']
    return {**metrics, 'baseline_correct': base['correct'], 'correct_gain': gain, 'selected': selected,
            'routed': routed, 'paired': paired, 'gate_met': selected is not None and gain >= MINIMUM_GAIN}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--context', action='store_true')
    modes.add_argument('--wide-frame', action='store_true')
    args = parser.parse_args()
    if args.wide_frame:
        run_id, views, margins = WIDE_RUN_ID, ('frame',), (1.0,)
        decision, architecture = 'D-E083', 'wide_full_frame'
    elif args.context:
        run_id, views, margins = CONTEXT_RUN_ID, ('low', 'high'), (0.05, 0.10)
        decision, architecture = 'D-E073', 'selective_long_axis_context'
    else:
        run_id, views, margins = RUN_ID, ('flip',), MARGINS
        decision, architecture = 'D-E065', 'selective_horizontal_flip'
    started = time.perf_counter()
    output, provenance = reserve_run(run_id)
    row = result_row(run_id, 'Codex', provenance, architecture, REFERENCE, decision)
    row.update(hypothesis='Additional views resolve close E062 votes', reference_run=REFERENCE)
    completion = {'status': 'failed'}
    try:
        torch.set_num_threads(4)
        snapshot_sources(output)
        write_json(output/'config.json', {'reference': REFERENCE, 'fitting_source': FITTING_SOURCE, 'members': MEMBERS,
                   'margins': margins, 'views': views, 'variants': VARIANTS,
                   'min_source_aspect_ratio': WIDE_ASPECT_THRESHOLD if args.wide_frame else None,
                   'minimum_validation_gain': MINIMUM_GAIN, 'batch': BATCH})
        with threadpool_limits(limits=4):
            metrics = evaluate(output, views, margins, args.wide_frame)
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
