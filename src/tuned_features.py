"""Extract checkpoint-bound fine-tuned ConvNeXt features from verified prefix caches."""

import argparse
import json
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .common import ROOT, sha256, write_json
from .dataset import SceneDataset, load_training_records
from .finetune import ActivationDataset, frozen_prefix, reserve_run, result_row, snapshot_sources
from .models import load_checkpoint
from .timm_models import state_digest
from .train import append_result


@torch.inference_mode()
def pooled(model, activations):
    return model.encoder.forward_head(model.encoder.norm_pre(model.encoder.stages[-1](activations)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--activation-directory', required=True, type=Path)
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--owner', required=True)
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    if min(args.cpu_threads, args.batch_size) < 1:
        parser.error('Threads and batch size must be positive')
    output, provenance = reserve_run(args.run_id)
    row = result_row(args.run_id, args.owner, provenance, 'fine_tuned_feature_extraction',
                     str(args.checkpoint), 'D-E025')
    row['hypothesis'] = 'Verified cached prefix activations reproduce fine-tuned encoder features'
    started = time.perf_counter()
    try:
        snapshot_sources(output)
        write_json(output / 'config.json', {key: str(value) if isinstance(value, Path) else value
                                             for key, value in vars(args).items()})
        torch.set_num_threads(args.cpu_threads)
        model, transform, checkpoint = load_checkpoint(args.checkpoint, torch.device('cpu'))
        model.eval().requires_grad_(False)
        fit, val, classes, metadata = load_training_records(args.data_dir, ROOT / 'splits')
        cache_path = args.activation_directory / 'activation_cache.json'
        cache = json.loads(cache_path.read_text())
        producer_config_path = args.activation_directory / 'config.json'
        producer_batch_size = json.loads(producer_config_path.read_text())['data']['batch_size']
        for key, expected in [('classes', classes), ('split_metadata', metadata),
                              ('preprocessing', checkpoint['preprocessing']),
                              ('pretrained_source', checkpoint['pretrained_source'])]:
            if cache[key] != expected or (key in checkpoint and checkpoint[key] != expected):
                raise ValueError(f'Activation/checkpoint {key} differs')
        prefix = frozen_prefix(model.encoder).eval()
        if state_digest(prefix) != cache['frozen_prefix_sha256']:
            raise ValueError('Fine-tuned checkpoint prefix differs from activation producer')
        hashes = {str(args.checkpoint): sha256(args.checkpoint), str(cache_path): sha256(cache_path),
                  str(producer_config_path): sha256(producer_config_path)}
        batches = {}
        for name, records in [('train', fit), ('validation', val)]:
            targets = torch.tensor([classes.index(label) for label in records['label']])
            ids = records['id'].tolist()
            split = cache['splits'][name]
            if split['ids'] != ids or split['targets'] != targets.tolist():
                raise ValueError('Activation rows differ from committed split order/targets')
            activation_path = args.activation_directory / f'{name}_activations.npy'
            dataset = ActivationDataset(activation_path, targets)
            try:
                if dataset.values.dtype != np.float32 or len(dataset.values) != len(ids):
                    raise ValueError('Activation storage shape or dtype differs')
                # Match original batch shapes to avoid CPU kernel roundoff from
                # comparing batch-one forwards with batch-eight cache production.
                for index in sorted({0, (len(records) - 1) // producer_batch_size * producer_batch_size}):
                    ending = min(index + producer_batch_size, len(records))
                    samples = SceneDataset(records.iloc[index:ending], args.data_dir / 'images', classes, transform)
                    images, sample_targets, sample_ids = next(iter(DataLoader(samples, batch_size=producer_batch_size)))
                    assert list(sample_ids) == ids[index:ending] and torch.equal(sample_targets, targets[index:ending])
                    with torch.inference_mode():
                        direct_prefix = prefix(images)
                        stored_prefix = torch.from_numpy(dataset.values[index:ending].copy())
                        torch.testing.assert_close(direct_prefix, stored_prefix, rtol=1e-4, atol=1e-5)
                features = []
                for activations, _ in tqdm(DataLoader(dataset, batch_size=args.batch_size, shuffle=False),
                                           desc=f'Fine-tuned features {name}', mininterval=5):
                    features.append(pooled(model, activations).cpu())
                values = torch.cat(features)
                if not torch.isfinite(values).all() or (values.norm(dim=1) <= 1e-12).any():
                    raise ValueError('Invalid fine-tuned features')
                batches[name] = (values, targets, ids)
            finally:
                dataset.close()
            hashes[str(activation_path)] = sha256(activation_path)
        saved = pd.read_csv(args.checkpoint.parent / 'val_predictions.csv', dtype={'id': str})
        features, targets, ids = batches['validation']
        if ids != saved['id'].tolist() or saved['true_label'].tolist() != [classes[t] for t in targets.tolist()]:
            raise ValueError('Saved fine-tuned predictions differ from cache IDs/labels')
        with torch.inference_mode():
            probabilities = model.head(features).softmax(1).numpy()
        expected = saved[['p_' + label for label in classes]].to_numpy()
        np.testing.assert_allclose(probabilities, expected, rtol=0, atol=1e-5)
        if not np.array_equal(probabilities.argmax(1), expected.argmax(1)):
            raise ValueError('Fine-tuned cached-head labels differ')
        torch.save({'batches': batches, 'classes': classes, 'split_metadata': metadata,
                    'preprocessing': checkpoint['preprocessing'], 'source': checkpoint['pretrained_source'],
                    'encoder_checkpoint_sha256': hashes[str(args.checkpoint)]}, output / 'features.pt')
        write_json(output / 'input_sha256.json', hashes)
        verification = {'feature_cache_sha256': sha256(output / 'features.pt'),
                        'encoder_checkpoint_sha256': hashes[str(args.checkpoint)],
                        'frozen_prefix_matches': True, 'sampled_full_image_prefixes_match': True,
                        'all_cached_scene_head_labels_match': True,
                        'max_probability_difference': float(np.abs(probabilities - expected).max()),
                        'fitting_examples': len(fit), 'validation_examples': len(val),
                        'scope': 'Feature extraction and parity only; no new trained-model accuracy claim'}
        write_json(output / 'verification.json', verification)
        row.update(status='completed')
        print(verification, flush=True)
    except Exception:
        (output / 'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        row['train_minutes'] = (time.perf_counter() - started) / 60
        append_result(row)


if __name__ == '__main__':
    main()
