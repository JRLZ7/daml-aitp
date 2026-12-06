"""Measure full-network augmented CPU steps; never report a benchmark as accuracy."""

import argparse
from pathlib import Path
import time
import traceback

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from .common import ROOT, seed_everything, write_json
from .dataset import SceneDataset, load_training_records
from .finetune import reserve_run, result_row, snapshot_sources
from .models import load_checkpoint
from .train import append_result


def augmented_transform(policy, size=224):
    data = policy['data_config']
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(.7, 1.), ratio=(.9, 1.1),
                                     interpolation=InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=.1, contrast=.1, saturation=.1, hue=.02),
        transforms.ToTensor(), transforms.Normalize(data['mean'], data['std']),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--split-dir', type=Path, default=ROOT / 'splits')
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--owner', required=True)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--cpu-threads', type=int, default=8)
    parser.add_argument('--steps', type=int, default=2)
    args = parser.parse_args()
    if min(args.batch_size, args.cpu_threads, args.steps) < 1:
        parser.error('Batch size, CPU threads and timed steps must be positive')
    output, provenance = reserve_run(args.run_id)
    row = result_row(args.run_id, args.owner, provenance, 'convnext_base',
                     'convnext_base.fb_in22k_ft_in1k', 'D-E018')
    row['hypothesis'] = 'Measure CPU cost of full-network augmented training before selecting an epoch budget'
    started = time.perf_counter()
    try:
        snapshot_sources(output)
        write_json(output / 'config.json', {key: str(value) if isinstance(value, Path) else value
                                          for key, value in vars(args).items()})
        seed_everything(42)
        torch.set_num_threads(args.cpu_threads)
        model, _, checkpoint = load_checkpoint(args.checkpoint, 'cpu')
        fit, val, classes, metadata = load_training_records(args.data_dir, args.split_dir)
        if classes != checkpoint['classes'] or metadata != checkpoint['split_metadata']:
            raise ValueError('Benchmark checkpoint and shared data differ')
        dataset = SceneDataset(fit.iloc[:args.batch_size], args.data_dir / 'images', classes,
                               augmented_transform(checkpoint['preprocessing']))
        images, labels, ids = next(iter(DataLoader(dataset, batch_size=args.batch_size)))
        model.train().requires_grad_(True)
        optimizer = torch.optim.AdamW([
            {'params': model.encoder.parameters(), 'lr': 1e-5},
            {'params': model.head.parameters(), 'lr': 1e-4}], weight_decay=.05, foreach=False)
        criterion = nn.CrossEntropyLoss(label_smoothing=.1)
        times = []
        for step in range(args.steps + 1):
            tick = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite benchmark loss')
            loss.backward()
            optimizer.step()
            seconds = time.perf_counter() - tick
            if step:
                times.append(seconds)
            print(f'CPU profile step {step}: {seconds:.3f}s; loss={loss.item():.6f}', flush=True)
        average = sum(times) / len(times)
        result = {'timed_seconds': times, 'mean_step_seconds': average,
                  'batch_size': len(images), 'train_size': 224, 'cpu_threads': args.cpu_threads,
                  'training_only_minutes_per_epoch_estimate': average * ((len(fit) + len(images) - 1) // len(images)) / 60,
                  'fitting_ids_used': list(ids), 'validation_examples_fitted': 0,
                  'accuracy_measured': False, 'weights_retained': False,
                  'caveat': 'Measured under concurrent E015/E017 load; excludes image decoding, 288px validation and checkpoint I/O'}
        write_json(output / 'metrics.json', result)
        row['status'] = 'completed'
        print(result, flush=True)
    except Exception:
        (output / 'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        row['train_minutes'] = (time.perf_counter() - started) / 60
        append_result(row)


if __name__ == '__main__':
    main()
