"""Deploy verified CPU center, center/flip TTA, or fixed category-reference blends."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

from .category_voting import checked_manifest, weighted_probabilities
from .common import repo_path, sha256
from .dataset import SceneDataset
from .evaluate import predict_probabilities
from .models import load_checkpoint
from .voting import infer_members


def neural_image_views(model, transform, records, image_root, classes, batch_size, include_flip=True):
    policies = [transform]
    if include_flip:
        policies.append(T.Compose([T.RandomHorizontalFlip(1.), transform]))
    values, first_targets = [], None
    for policy in policies:
        dataset = SceneDataset(records, image_root, classes, policy)
        ids, targets, probabilities = predict_probabilities(
            model, DataLoader(dataset, batch_size=batch_size, shuffle=False), torch.device('cpu'))
        if ids != records.id.tolist() or first_targets is not None and not np.array_equal(targets, first_targets):
            raise ValueError('Neural image-view rows differ')
        first_targets = targets
        values.append(probabilities)
    return records.id.tolist(), first_targets, values


def infer_variant(run_dir, records, image_root, classes, variant, batch_size):
    run_dir = Path(run_dir)
    proof = json.loads((run_dir/'verification.json').read_text())
    checkpoint_path = run_dir/'best.pt'
    if not proof['full_image_labels_match_all_variants'] or sha256(checkpoint_path) != proof['checkpoint_sha256']:
        raise ValueError('Augmented prediction requires an unchanged image-verified checkpoint')
    model, transform, checkpoint = load_checkpoint(checkpoint_path, torch.device('cpu'))
    if checkpoint['classes'] != classes or variant not in ('center', 'tta', 'ensemble'):
        raise ValueError('Unsupported augmented prediction classes/variant')
    _, _, views = neural_image_views(model, transform, records, image_root, classes, batch_size,
                                      include_flip=variant != 'center')
    del model
    values = views[0] if variant == 'center' else (views[0].astype(np.float64)+views[1].astype(np.float64))/2
    if variant == 'ensemble':
        inference = checkpoint['config']['inference']
        if not inference.get('reference_manifest'):
            raise ValueError('This older run has no pinned deployment reference manifest')
        path = repo_path(inference['reference_manifest'])
        if sha256(path) != inference['reference_manifest_sha256']:
            raise ValueError('Augmented deployment reference manifest changed')
        reference = checked_manifest(path)
        if reference['classes'] != classes or reference['split_metadata'] != checkpoint['split_metadata']:
            raise ValueError('Augmented/reference metadata differ')
        arrays = infer_members(reference, records, image_root, batch_size)
        mode = inference['reference_mode']
        if mode not in ('equal', 'weighted') or inference['new_tta_weight'] != .5:
            raise ValueError('Unsupported augmented blend rule')
        old = np.mean(arrays, axis=0) if mode == 'equal' else weighted_probabilities(arrays, np.asarray(reference['weights']))
        values = .5*values + .5*old
    if (values.shape != (len(records), len(classes)) or not np.isfinite(values).all() or
            (values < 0).any() or not np.allclose(values.sum(1), 1., atol=1e-5, rtol=0)):
        raise ValueError('Invalid augmented prediction probabilities')
    return values


def predict(args):
    if args.output.exists() or min(args.batch_size, args.cpu_threads) < 1:
        raise ValueError('Prediction output exists or CPU/batch settings are invalid')
    classes = pd.read_csv(args.data_dir/'classes.csv', dtype=str)['label'].tolist()
    records = pd.read_csv(args.data_dir/'test.csv', dtype=str)[['id', 'file_path']]
    sample = pd.read_csv(args.data_dir/'sample_submission.csv', dtype=str)
    if (list(sample.columns) != ['id', 'label'] or not records.id.is_unique or not sample.id.is_unique or
            set(records.id) != set(sample.id)):
        raise ValueError('Invalid augmented prediction test/sample IDs')
    torch.set_num_threads(args.cpu_threads)
    probabilities = infer_variant(args.run_dir, records, args.data_dir/'images', classes, args.variant, args.batch_size)
    labels = pd.Series([classes[index] for index in probabilities.argmax(1)], index=records.id)
    result = pd.DataFrame({'id': sample.id, 'label': sample.id.map(labels)})
    if result.isna().any().any():
        raise ValueError('Incomplete augmented predictions')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f'Saved {len(result)} predictions to {args.output}; nothing uploaded.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--variant', choices=['center', 'tta', 'ensemble'], required=True)
    parser.add_argument('--data-dir', type=Path, default=repo_path('data'))
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    predict(parser.parse_args())


if __name__ == '__main__':
    main()
