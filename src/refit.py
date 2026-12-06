"""Refit a selected frozen recipe on all provided labeled images, with no validation score."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .adapt import AugmentedRecords, train_transform
from .common import ROOT, choose_device, git_state, repo_path, sha256, write_json
from .confirm_views import fixed_head
from .dataset import load_training_records
from .models import load_checkpoint
from .regularization import check_cached_batch
from .timm_models import state_digest
from .train import append_result, extract_features
from .views import make_views


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--feature-cache', type=Path, required=True)
    parser.add_argument('--augmentation-cache', type=Path)
    parser.add_argument('--ten-view', action='store_true')
    parser.add_argument('--run-id', default='S003-refit-v1')
    parser.add_argument('--reference-run', required=True)
    parser.add_argument('--owner', required=True)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    args = parser.parse_args()
    note = ROOT / 'experiments/notes' / f'{args.run_id}.md'
    if not note.is_file() or args.run_id in pd.read_csv(ROOT / 'experiments/results.csv').run_id.tolist():
        raise ValueError('Missing final-refit note or duplicate run ID')
    output = ROOT / 'outputs' / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    provenance = git_state()
    torch.set_num_threads(4)
    model, _, parent = load_checkpoint(args.checkpoint, torch.device('cpu'))
    if parent.get('confirmation_only') or parent.get('diagnostic_smoke_only'):
        raise ValueError('Refit must use the original selected recipe, not a confirmation/smoke checkpoint')
    model.encoder.requires_grad_(False).eval()
    digest = state_digest(model.encoder)
    cache = torch.load(args.feature_cache, map_location='cpu', weights_only=True)
    data = ROOT / 'data/raw'
    old_fit, old_val, classes, metadata = load_training_records(data, ROOT / 'splits')
    if (cache['classes'] != classes or cache['split_metadata'] != metadata or
            parent['classes'] != classes or parent['split_metadata'] != metadata or
            cache['preprocessing'] != parent['preprocessing'] or
            cache['source']['sha256'] != parent['pretrained_source']['sha256']):
        raise ValueError('Refit parent/cache/split/class/policy mismatch')
    for name, records in [('train', old_fit), ('validation', old_val)]:
        check_cached_batch(cache['batches'][name], records, classes)
    features = torch.cat([cache['batches']['train'][0], cache['batches']['validation'][0]])
    targets = torch.cat([cache['batches']['train'][1], cache['batches']['validation'][1]])
    ids = cache['batches']['train'][2] + cache['batches']['validation'][2]
    records = pd.read_csv(data / 'train.csv', dtype=str).sort_values('id').reset_index(drop=True)
    lookup = {identifier: i for i, identifier in enumerate(ids)}
    index = torch.tensor([lookup[i] for i in records.id])
    features, targets = features[index], targets[index]
    mapping = {c: i for i, c in enumerate(classes)}
    if not np.array_equal(targets.numpy(), records.label.map(mapping)):
        raise ValueError('Final fitting feature labels mismatch')
    pool = features.unsqueeze(0)
    if args.augmentation_cache:
        augmented = torch.load(args.augmentation_cache, map_location='cpu', weights_only=True)
        if (augmented['ids'] != old_fit.id.tolist() or augmented['classes'] != classes or
                augmented['source_encoder_digest'] != digest):
            raise ValueError('Augmented final-fitting feature lineage differs')
        pool = pool.repeat(3, 1, 1)
        old_lookup = {identifier: i for i, identifier in enumerate(augmented['ids'])}
        available = [i for i, identifier in enumerate(records.id) if identifier in old_lookup]
        pool[:, available] = augmented['features'][:, [old_lookup[records.id.iloc[i]] for i in available]]
        missing = [i for i, identifier in enumerate(records.id) if identifier not in old_lookup]
        device = choose_device(args.device)
        model.encoder.to(device)
        transform = train_transform(augmented['augmentation'], parent['preprocessing'])
        for view in (1, 2):
            loader = DataLoader(AugmentedRecords(records.iloc[missing], data / 'images', classes, transform, 42, view),
                                batch_size=16, shuffle=False, num_workers=0)
            additional, additional_targets, additional_ids = extract_features(model.encoder, loader, device, f'Final augmented view {view}')
            if additional_ids != records.iloc[missing].id.tolist() or not torch.equal(additional_targets, targets[missing]):
                raise ValueError('Additional final-fitting row mismatch')
            pool[view, missing] = additional
        model.encoder.cpu()
    epochs = parent['best_epoch']
    settings = {'seed': 42, 'learning_rate': .001, 'weight_decay': .0001, 'head_batch_size': 128}
    config = {'source_checkpoint': str(args.checkpoint), 'source_checkpoint_sha256': sha256(args.checkpoint),
              'feature_cache': str(args.feature_cache), 'feature_cache_sha256': sha256(args.feature_cache),
              'augmentation_cache': str(args.augmentation_cache) if args.augmentation_cache else None,
              'augmentation_cache_sha256': sha256(args.augmentation_cache) if args.augmentation_cache else None,
              'epochs_locked_from_selection': epochs, 'training': settings, 'fitting_rows': len(records),
              'validation_rows': 0, 'test_fitting_rows': 0, 'ten_view_inference': args.ten_view,
              'reference_run': args.reference_run}
    write_json(output / 'config.json', config)
    write_json(output / 'git.json', provenance)
    (output / 'environment.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    fixed_head(model.head, pool, targets, epochs, bool(args.augmentation_cache), settings)
    if state_digest(model.encoder) != digest:
        raise ValueError('Frozen final-refit encoder changed')
    checkpoint = {k: v for k, v in parent.items() if k != 'state_dict'}
    checkpoint.update(state_dict=model.state_dict(), config=config, provenance=provenance,
                      training_scope='all_labeled_frozen_head', head_initialization='fresh_seed42',
                      parent_checkpoint_sha256=sha256(args.checkpoint),
                      split_metadata={'manifest_sha256': metadata['manifest_sha256'], 'train_rows': len(records),
                                      'validation_rows': 0, 'selection_split_metadata': metadata},
                      all_labeled_refit=True, final_validation_accuracy=None, best_epoch=epochs)
    records[['id']].to_csv(output / 'fitting_ids.csv', index=False)
    checkpoint['split_metadata']['fitting_ids_sha256'] = sha256(output / 'fitting_ids.csv')
    write_json(output / 'fitting_metadata.json', checkpoint['split_metadata'])
    write_json(output / 'class_order.json', classes)
    write_json(output / 'pretrained_source.json', parent['pretrained_source'])
    path = output / 'best.pt'
    torch.save(checkpoint, path)
    checksum = sha256(path)
    (output / 'best.pt.sha256').write_text(f'{checksum}  best.pt\n')
    result = {'fitting_rows': len(records), 'validation_rows': 0, 'epochs_locked': epochs,
              'checkpoint_sha256': checksum, 'encoder_unchanged': True,
              'new_validation_accuracy_available': False, 'test_inference_performed': False,
              'train_minutes': (time.perf_counter() - started) / 60}
    if args.ten_view:
        _, policy = make_views(parent['preprocessing'])
        write_json(output / 'recipe.json', {'checkpoint': str(path.relative_to(ROOT)), 'checkpoint_sha256': checksum,
                   'classes': classes, 'split_metadata': checkpoint['split_metadata'], 'views': policy,
                   'image_batch_size': 8, 'feature_batch_size': 16})
    write_json(output / 'metrics.json', result)
    append_result({'run_id': args.run_id, 'date': datetime.now(ZoneInfo('America/New_York')).date().isoformat(),
                   'owner': args.owner, 'decision_id': 'D-S003', 'hypothesis': 'Refit a locked selected recipe on all permitted labels',
                   'reference_run': args.reference_run, 'status': 'completed', 'code_commit': provenance['commit'],
                   'dirty_worktree': provenance['dirty'], 'config_path': str((output / 'config.json').relative_to(ROOT)),
                   'split_metadata_path': str((output / 'fitting_metadata.json').relative_to(ROOT)), 'seed': 42, 'architecture': parent['architecture'],
                   'pretrained_source': parent['pretrained_weights'], 'val_accuracy': '', 'val_examples': '', 'train_minutes': result['train_minutes'],
                   'artifacts_path': str(output.relative_to(ROOT)), 'notes_path': str(note.relative_to(ROOT))})
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
