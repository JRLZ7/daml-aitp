"""Build fresh augmented caches before the trainable stage2 tail (D-E034)."""

import argparse
from importlib.metadata import version
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

from .augmentation_cache import SeededSceneDataset, augmentation_transform, create_view
from .common import load_config, repo_path, sha256, write_json
from .convnext_suffix import prefix_for_suffix, suffix_logits
from .dataset import SceneDataset, load_training_records
from .finetune import reserve_run, result_row, snapshot_sources
from .models import load_checkpoint
from .timm_models import state_digest
from .train import append_result


@torch.inference_mode()
def build_cache(config, output):
    torch.set_num_threads(config['training']['cpu_threads'])
    count = config['training']['stage2_trainable_blocks']
    initial_path = repo_path(config['source']['checkpoint'])
    initial_hash = sha256(initial_path)
    if config['source']['expected_checkpoint_sha256'] != initial_hash:
        raise ValueError('Initial checkpoint hash differs')
    model, evaluation, checkpoint = load_checkpoint(initial_path, torch.device('cpu'))
    if checkpoint['architecture'] != 'convnext_base' or count < 1:
        raise ValueError('Deeper cache requires ConvNeXt with an explicit stage2 tail')
    model.eval().requires_grad_(False)
    prefix = prefix_for_suffix(model.encoder, count).eval()
    prefix_hash = state_digest(prefix)
    fit, val, classes, metadata = load_training_records(repo_path(config['data']['directory']),
                                                       repo_path(config['data']['split_directory']))
    if checkpoint['classes'] != classes or checkpoint['split_metadata'] != metadata:
        raise ValueError('Checkpoint classes/split differ from committed records')
    image_root = repo_path(config['data']['directory'])/'images'
    batch_size = config['cache']['batch_size']
    train_transform = augmentation_transform(config['augmentation'], checkpoint['preprocessing'])
    write_json(output/'environment.json', {'python': sys.version, 'torch': torch.__version__,
               'device': 'cpu', 'torch_threads': torch.get_num_threads(),
               'packages': {name: version(name) for name in ['torch', 'torchvision', 'timm', 'numpy', 'pandas', 'Pillow']}})
    (output/'environment.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    shape = None
    # Verify the new boundary composes to the original full model before caching.
    for records in [fit, val]:
        for begin in sorted({0, (len(records)-1)//batch_size*batch_size}):
            dataset = SceneDataset(records.iloc[begin:begin+batch_size], image_root, classes, evaluation)
            images, _, _ = next(iter(DataLoader(dataset, batch_size=batch_size)))
            activations = prefix(images)
            current_shape = list(activations.shape[1:])
            if shape is not None and shape != current_shape:
                raise ValueError('Deeper prefix shapes differ')
            shape = current_shape
            torch.testing.assert_close(suffix_logits(model, activations, count), model(images), rtol=1e-4, atol=1e-5)
    manifest = {'classes': classes, 'split_metadata': metadata, 'preprocessing': checkpoint['preprocessing'],
                'pretrained_source': checkpoint['pretrained_source'], 'frozen_prefix_sha256': prefix_hash,
                'initial_checkpoint_sha256': initial_hash, 'stage2_trainable_blocks': count,
                'activation_shape': shape, 'augmentation': config['augmentation'], 'seed': config['project']['seed'],
                'seed_rule': 'SHA256(seed|view|id) first8 little-endian modulo 2**63-1, forked CPU Torch RNG',
                'training_transform': repr(train_transform),
                'splits': {name: {'ids': records.id.tolist(), 'targets': [classes.index(x) for x in records.label]}
                           for name, records in [('train', fit), ('validation', val)]},
                'train_views': [], 'validation_views': {}, 'file_sha256': {}, 'complete': False}
    variants = [('train_center', 'train', fit, evaluation), ('validation_center', 'validation', val, evaluation),
                ('validation_hflip', 'validation', val, T.Compose([T.RandomHorizontalFlip(1.), evaluation]))]
    variants += [(f'train_aug{index}', 'train', fit, train_transform) for index in range(config['augmentation']['views'])]
    write_json(output/'progress.json', manifest)
    for name, split, records, transform in variants:
        started = time.perf_counter()
        path = output/(name+'.npy')
        dataset = SeededSceneDataset(records, image_root, classes, transform, seed=config['project']['seed'], view=name)
        ids, targets = create_view(prefix, dataset, path, shape, batch_size)
        if ids != manifest['splits'][split]['ids'] or targets != manifest['splits'][split]['targets']:
            raise ValueError('Deeper cache IDs/targets differ')
        manifest['file_sha256'][str(path)] = sha256(path)
        if split == 'train':
            manifest['train_views'].append(str(path))
        else:
            manifest['validation_views'][name.removeprefix('validation_')] = str(path)
        write_json(output/'progress.json', manifest)
        print({'completed_view': name, 'examples': len(records), 'minutes': (time.perf_counter()-started)/60}, flush=True)
    if state_digest(prefix) != prefix_hash or sha256(initial_path) != initial_hash:
        raise ValueError('Frozen prefix/source changed during deeper cache creation')
    manifest['complete'] = True
    write_json(output/'progress.json', manifest)
    write_json(output/'augmentation_cache.json', manifest)
    verification = {'all_ids_targets_match': True, 'frozen_prefix_unchanged': True,
                    'sampled_source_images_match': True, 'sampled_boundary_composition_matches': True,
                    'training_views': len(manifest['train_views']), 'stage2_trainable_blocks': count,
                    'fitting_examples': len(fit), 'validation_examples': len(val),
                    'manifest_sha256': sha256(output/'augmentation_cache.json'),
                    'scope': 'Cache construction only; no trained-model accuracy claim'}
    write_json(output/'verification.json', verification)
    return verification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--owner', required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    output, provenance = reserve_run(args.run_id)
    row = result_row(args.run_id, args.owner, provenance, 'deeper_augmentation_prefix_cache',
                     config['source']['checkpoint'], config['experiment']['decision_id'])
    row.update(hypothesis='Earlier cache boundary permits deeper adaptation of the existing ConvNeXt',
               reference_run=config['experiment']['reference_run'])
    started = time.perf_counter()
    try:
        snapshot_sources(output)
        write_json(output/'config.json', config)
        print(build_cache(config, output), flush=True)
        row['status'] = 'completed'
    except Exception:
        (output/'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        row['train_minutes'] = (time.perf_counter()-started)/60
        append_result(row)


if __name__ == '__main__':
    main()
