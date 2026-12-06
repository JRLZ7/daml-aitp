"""Deterministic fitting augmentations through an exactly unchanged ConvNeXt prefix."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T
from tqdm import tqdm

from .common import load_config, repo_path, sha256, write_json
from .dataset import SceneDataset, load_training_records
from .finetune import frozen_prefix, reserve_run, result_row, snapshot_sources
from .models import load_checkpoint
from .timm_models import state_digest
from .train import append_result


def view_seed(seed, view, identifier):
    return int.from_bytes(hashlib.sha256(f'{seed}|{view}|{identifier}'.encode()).digest()[:8], 'little') % (2**63 - 1)


class SeededSceneDataset(SceneDataset):
    def __init__(self, *args, seed, view, **kwargs):
        super().__init__(*args, **kwargs)
        self.seed, self.view = seed, view

    def __getitem__(self, index):
        identifier = self.records.iloc[index]['id']
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(view_seed(self.seed, self.view, identifier))
            return super().__getitem__(index)


def augmentation_transform(spec, policy):
    data = policy['data_config']
    return T.Compose([T.RandomResizedCrop(data['input_size'][-2:], scale=tuple(spec['scale']),
                                         ratio=tuple(spec['ratio']), interpolation=T.InterpolationMode.BICUBIC,
                                         antialias=True),
                      T.RandomHorizontalFlip(spec['horizontal_flip']),
                      T.ColorJitter(*spec['color_jitter']), T.ToTensor(),
                      T.Normalize(data['mean'], data['std'])])


@torch.inference_mode()
def verify_original(prefix, records, classes, image_root, transform, path, expected, batch_size):
    targets = [classes.index(label) for label in records['label']]
    if expected['ids'] != records['id'].tolist() or expected['targets'] != targets:
        raise ValueError('Original activation rows differ from committed records')
    values = np.load(path, mmap_mode='r')
    try:
        if len(values) != len(records) or values.dtype != np.float32:
            raise ValueError('Original cache dimensions/dtype differ')
        for begin in sorted({0, (len(records) - 1) // batch_size * batch_size}):
            ending = min(begin + batch_size, len(records))
            dataset = SceneDataset(records.iloc[begin:ending], image_root, classes, transform)
            images, _, identifiers = next(iter(DataLoader(dataset, batch_size=batch_size)))
            if list(identifiers) != records['id'].iloc[begin:ending].tolist():
                raise ValueError('Original image/cache ID order differs')
            torch.testing.assert_close(prefix(images), torch.from_numpy(values[begin:ending].copy()),
                                       rtol=1e-4, atol=1e-5)
        return list(values.shape[1:])
    finally:
        values._mmap.close()


@torch.inference_mode()
def create_view(prefix, dataset, path, expected_shape, batch_size):
    mapped = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32,
                                       shape=(len(dataset), *expected_shape))
    offset, ids, targets = 0, [], []
    try:
        for images, labels, identifiers in tqdm(DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                                           num_workers=0), desc=path.stem, mininterval=5):
            values = prefix(images)
            if list(values.shape[1:]) != expected_shape or not torch.isfinite(values).all():
                raise ValueError('Invalid augmented prefix output')
            ending = offset + len(labels)
            mapped[offset:ending] = values.numpy()
            offset = ending
            ids.extend(identifiers)
            targets.extend(labels.tolist())
        if offset != len(dataset):
            raise ValueError('Incomplete augmentation cache')
        mapped.flush()
        # Reload source images/augmentation independently; RNG is ID/view bound.
        for begin in sorted({0, (len(dataset) - 1) // batch_size * batch_size}):
            batch = [dataset[index] for index in range(begin, min(begin + batch_size, len(dataset)))]
            images = torch.stack([sample[0] for sample in batch])
            torch.testing.assert_close(prefix(images), torch.from_numpy(mapped[begin:begin + len(batch)].copy()),
                                       rtol=1e-4, atol=1e-5)
        return ids, targets
    finally:
        mapped._mmap.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--owner', required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    output, provenance = reserve_run(args.run_id)
    row = result_row(args.run_id, args.owner, provenance, 'augmentation_prefix_cache',
                     config['source']['checkpoint'], 'D-E031')
    row.update(hypothesis='Deterministic fitting views preserve prefix provenance for augmented fine-tuning',
               reference_run=config['experiment']['reference_run'])
    started = time.perf_counter()
    try:
        snapshot_sources(output)
        write_json(output / 'config.json', config)
        torch.set_num_threads(config['training']['cpu_threads'])
        initial = repo_path(config['source']['checkpoint'])
        original = repo_path(config['source']['activation_directory'])
        model, evaluation, checkpoint = load_checkpoint(initial, torch.device('cpu'))
        model.eval().requires_grad_(False)
        if checkpoint['architecture'] != 'convnext_base':
            raise ValueError('This cache boundary supports ConvNeXt Base only')
        prefix = frozen_prefix(model.encoder).eval()
        original_meta_path = original / 'activation_cache.json'
        original_meta = json.loads(original_meta_path.read_text())
        fit, val, classes, metadata = load_training_records(repo_path(config['data']['directory']),
                                                           repo_path(config['data']['split_directory']))
        for key, value in [('classes', classes), ('split_metadata', metadata),
                           ('preprocessing', checkpoint['preprocessing']),
                           ('pretrained_source', checkpoint['pretrained_source'])]:
            if original_meta[key] != value or checkpoint.get(key, value) != value:
                raise ValueError(f'Original/selected checkpoint {key} differs')
        prefix_hash = state_digest(prefix)
        if prefix_hash != original_meta['frozen_prefix_sha256']:
            raise ValueError('Frozen prefix differs from original producer')
        original_batch = json.loads((original / 'config.json').read_text())['data']['batch_size']
        image_root = repo_path(config['data']['directory']) / 'images'
        shapes, file_hashes = {}, {}
        for name, records in [('train', fit), ('validation', val)]:
            path = original / f'{name}_activations.npy'
            shapes[name] = verify_original(prefix, records, classes, image_root, evaluation,
                                           path, original_meta['splits'][name], original_batch)
            file_hashes[str(path)] = sha256(path)
        training_transform = augmentation_transform(config['augmentation'], checkpoint['preprocessing'])
        manifest = {'classes': classes, 'split_metadata': metadata, 'preprocessing': checkpoint['preprocessing'],
                    'pretrained_source': checkpoint['pretrained_source'], 'frozen_prefix_sha256': prefix_hash,
                    'initial_checkpoint_sha256': sha256(initial), 'original_metadata_sha256': sha256(original_meta_path),
                    'augmentation': config['augmentation'], 'seed': config['project']['seed'],
                    'seed_rule': 'SHA256(seed|view|id) first8 little-endian modulo 2**63-1, forked CPU Torch RNG',
                    'training_transform': repr(training_transform), 'splits': original_meta['splits'],
                    'train_views': [str(original / 'train_activations.npy')],
                    'validation_views': {'center': str(original / 'validation_activations.npy')},
                    'file_sha256': file_hashes, 'complete': False}
        write_json(output / 'progress.json', manifest)
        variants = [('validation_hflip', 'validation', val,
                      T.Compose([T.RandomHorizontalFlip(1.), evaluation]))]
        variants += [(f'train_aug{index}', 'train', fit, training_transform)
                     for index in range(config['augmentation']['views'])]
        for name, split_name, records, transform in variants:
            path = output / f'{name}.npy'
            dataset = SeededSceneDataset(records, image_root, classes, transform,
                                         seed=config['project']['seed'], view=name)
            view_started = time.perf_counter()
            ids, targets = create_view(prefix, dataset, path, shapes[split_name], original_batch)
            if ids != records['id'].tolist() or targets != original_meta['splits'][split_name]['targets']:
                raise ValueError('New augmentation rows differ')
            file_hashes[str(path)] = sha256(path)
            if split_name == 'train':
                manifest['train_views'].append(str(path))
            else:
                manifest['validation_views']['hflip'] = str(path)
            write_json(output / 'progress.json', manifest)
            print({'completed_view': name, 'examples': len(records),
                   'minutes': (time.perf_counter()-view_started)/60, 'sha256': file_hashes[str(path)]}, flush=True)
        if state_digest(prefix) != prefix_hash:
            raise ValueError('Frozen prefix changed during augmentation caching')
        manifest['complete'] = True
        write_json(output / 'progress.json', manifest)
        write_json(output / 'augmentation_cache.json', manifest)
        write_json(output / 'verification.json', {'all_ids_targets_match': True, 'frozen_prefix_unchanged': True,
                   'sampled_source_images_match': True, 'training_views': len(manifest['train_views']),
                   'fitting_examples': len(fit), 'validation_examples': len(val),
                   'manifest_sha256': sha256(output / 'augmentation_cache.json'),
                   'scope': 'Cache construction only; no trained-model accuracy claim'})
        row['status'] = 'completed'
        print({'cache_complete': True, 'training_views': len(manifest['train_views'])}, flush=True)
    except Exception:
        (output / 'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        row['train_minutes'] = (time.perf_counter()-started)/60
        append_result(row)


if __name__ == '__main__':
    main()
