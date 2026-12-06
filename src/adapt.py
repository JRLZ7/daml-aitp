"""Matched augmented head-only and ConvNeXt adaptation, with CUDA AMP support."""

import argparse
from contextlib import nullcontext
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

from .common import (ROOT, choose_device, git_state, load_config, repo_path,
                     seed_everything, sha256, write_json)
from .dataset import SceneDataset, load_training_records
from .evaluate import predict_probabilities, save_validation
from .models import load_checkpoint
from .regularization import paired_comparison
from .train import append_result


class AugmentedRecords(Dataset):
    """Per-ID/epoch CPU seeds make inputs independent of model RNG and batch size."""
    def __init__(self, records, image_root, classes, transform, seed, epoch):
        self.records = records.reset_index(drop=True)
        self.dataset = SceneDataset(self.records, image_root, classes, transform)
        self.seed, self.epoch = seed, epoch

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        identifier = self.records.iloc[index]['id']
        key = f'{self.seed}|{self.epoch}|{identifier}'.encode()
        seed = int.from_bytes(hashlib.sha256(key).digest()[:8], 'little') % (2**63 - 1)
        with torch.random.fork_rng(devices=[]):
            # Seed only CPU augmentation; do not reset CUDA/dropout RNG per sample.
            torch.random.default_generator.manual_seed(seed)
            return self.dataset[index]


def train_transform(augmentation, preprocessing):
    data = preprocessing['data_config']
    size = augmentation.get('input_size', data['input_size'][-1])
    if not isinstance(size, int) or size < 32 or size % 32:
        raise ValueError('Training input size must be a positive multiple of 32')
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=tuple(augmentation['scale']),
                                     ratio=tuple(augmentation['ratio']),
                                     interpolation=InterpolationMode.BICUBIC, antialias=True),
        transforms.RandomHorizontalFlip(augmentation['horizontal_flip']),
        transforms.ColorJitter(**augmentation['color_jitter']),
        transforms.ToTensor(), transforms.Normalize(data['mean'], data['std']),
    ])


def configure_scope(model, scope, training):
    if scope not in ('head-control', 'last-stage', 'full'):
        raise ValueError('Unsupported adaptation scope')
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith('head.') or scope == 'full' or
                                 (scope == 'last-stage' and name.startswith(
                                     ('encoder.stages.3.', 'encoder.head.norm.'))))
    # Evaluation mode suppresses stochastic layers; gradients still adapt selected weights.
    model.eval()
    groups = []
    for head in (True, False):
        for decay in (True, False):
            params = [p for n, p in model.named_parameters() if p.requires_grad and
                      n.startswith('head.') == head and (p.ndim > 1) == decay]
            if params:
                groups.append({'params': params,
                               'lr': training['head_lr'] if head else training['backbone_lr'],
                               'weight_decay': training['weight_decay'] if decay else 0.})
    return groups


def frozen_verification(model, parent_state):
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    changed, verified = [], 0
    for name, value in model.state_dict().items():
        equal = torch.equal(value.detach().cpu(), parent_state[name])
        if name not in trainable:
            if not equal:
                raise ValueError(f'Frozen state changed: {name}')
            verified += 1
        elif not equal:
            changed.append(name)
    if not any(n.startswith('head.') for n in changed):
        raise ValueError('The classifier did not update')
    return {'frozen_tensors_verified': verified, 'changed_trainable_tensors': changed}


def train_epoch(model, loader, optimizer, scaler, training, device, description):
    model.eval()
    criterion = nn.CrossEntropyLoss(label_smoothing=training['label_smoothing'])
    accumulation = training['accumulation_steps']
    effective_batch = loader.batch_size * accumulation
    optimizer.zero_grad(set_to_none=True)
    total_loss, correct, count, steps, skipped = 0., 0, 0, 0, 0
    image_hash, order_hash = hashlib.sha256(), hashlib.sha256()
    for index, (images, labels, ids) in enumerate(tqdm(loader, desc=description, mininterval=5)):
        image_hash.update(images.contiguous().numpy().tobytes())
        for identifier in ids:
            order_hash.update((identifier + '\n').encode())
        images, labels = images.to(device), labels.to(device)
        group_start = (index // accumulation) * effective_batch
        group_examples = min(effective_batch, len(loader.dataset) - group_start)
        use_amp = device.type == 'cuda' and training['cuda_amp']
        context = torch.autocast('cuda', dtype=torch.float16) if use_amp else nullcontext()
        with context:
            logits = model(images)
            loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite training loss')
        scaler.scale(loss * len(labels) / group_examples).backward()
        if (index + 1) % accumulation == 0 or index + 1 == len(loader):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                    training['gradient_clip'], error_if_nonfinite=not scaler.is_enabled())
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            overflow = scaler.get_scale() < previous_scale
            optimizer.zero_grad(set_to_none=True)
            steps += int(not overflow)
            skipped += int(overflow)
        total_loss += float(loss.detach()) * len(labels)
        correct += int((logits.detach().argmax(1) == labels).sum())
        count += len(labels)
    return {'train_online_smoothed_loss': total_loss / count,
            'train_online_augmented_accuracy': correct / count, 'optimizer_steps': steps,
            'amp_skipped_steps': skipped,
            'train_order_sha256': order_hash.hexdigest(), 'augmented_inputs_sha256': image_hash.hexdigest()}


def validate(model, loader, device):
    ids, targets, probabilities = predict_probabilities(model, loader, device)
    if not np.isfinite(probabilities).all():
        raise ValueError('Non-finite validation probabilities')
    return ids, targets, probabilities, {
        'val_accuracy': float((probabilities.argmax(1) == targets).mean()),
        'val_loss': float(-np.log(np.clip(probabilities[np.arange(len(targets)), targets], 1e-15, 1.)).mean()),
    }


def run_condition(config, scope, output, device, provenance, smoke):
    training, experiment = config['training'], config['experiment']
    seed_everything(training['seed'])
    fit, val, classes, metadata = load_training_records(
        repo_path(config['data']['directory']), repo_path(config['data']['split_directory']))
    if smoke:
        fit, val = fit.iloc[:16].copy(), val.iloc[:16].copy()
    source = repo_path(experiment['source_checkpoint'])
    if sha256(source) != experiment['source_checkpoint_sha256']:
        raise ValueError('Parent checkpoint checksum mismatch')
    model, validation_transform, parent = load_checkpoint(source, device)
    expected_arch = experiment.get('source_architecture', 'convnext_base')
    expected_weights = experiment.get('source_identifier', 'convnext_base.fb_in22k_ft_in1k')
    if (expected_arch not in ('convnext_base', 'convnextv2_base') or
            parent['architecture'] != expected_arch or parent['pretrained_weights'] != expected_weights or parent['classes'] != classes or
            parent['split_metadata'] != metadata):
        raise ValueError('Parent architecture, classes or shared split mismatch')
    if parent['preprocessing']['policy'] != 'timm_published_eval':
        raise ValueError('Expected the recorded E013 evaluation policy')
    augmentation = train_transform(config['augmentation'], parent['preprocessing'])
    image_root = repo_path(config['data']['directory']) / 'images'
    val_loader = DataLoader(SceneDataset(val, image_root, classes, validation_transform),
                            batch_size=training['batch_size'], shuffle=False, num_workers=0,
                            generator=torch.Generator().manual_seed(training['seed']))
    groups = configure_scope(model, scope, training)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    write_json(output / 'trainable_parameters.json', trainable)
    write_json(output / 'class_order.json', classes)
    write_json(output / 'split_metadata.json', metadata)
    write_json(output / 'pretrained_source.json', parent['pretrained_source'])
    ids, targets, probabilities, initial = validate(model, val_loader, device)
    initial_dir = output / 'parent_validation'
    initial_dir.mkdir()
    save_validation(initial_dir, ids, targets, probabilities, classes)
    write_json(output / 'initial_metrics.json', initial)
    parent_predictions = pd.read_csv(initial_dir / 'val_predictions.csv')
    optimizer = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: .1 + .9 * (1 + math.cos(math.pi * epoch / training['epochs'])) / 2)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and training['cuda_amp'])
    best_accuracy, best_epoch, history = -1., None, []
    for epoch in range(1, training['epochs'] + 1):
        started = time.perf_counter()
        seed_everything(training['seed'] + epoch)
        dataset = AugmentedRecords(fit, image_root, classes, augmentation, training['seed'], epoch)
        loader = DataLoader(dataset, batch_size=training['batch_size'], shuffle=True,
                            generator=torch.Generator().manual_seed(training['seed'] + epoch), num_workers=0)
        online = train_epoch(model, loader, optimizer, scaler, training, device,
                             f'{scope} {epoch}/{training["epochs"]}')
        ids, targets, probabilities, validation = validate(model, val_loader, device)
        record = {'epoch': epoch, **online, **validation,
                  'learning_rates': json.dumps(scheduler.get_last_lr()),
                  'epoch_seconds': time.perf_counter() - started}
        history.append(record)
        pd.DataFrame(history).to_csv(output / 'history.csv', index=False)
        if validation['val_accuracy'] > best_accuracy:
            best_accuracy, best_epoch = validation['val_accuracy'], epoch
            verification = frozen_verification(model, parent['state_dict'])
            if scope != 'head-control' and not any(n.startswith('encoder.') for n in verification['changed_trainable_tensors']):
                raise ValueError('Adaptation did not change encoder parameters')
            state = {n: v.detach().cpu().clone() for n, v in model.state_dict().items()}
            checkpoint = {k: v for k, v in parent.items() if k != 'state_dict'}
            checkpoint.update(state_dict=state, config=config, best_epoch=epoch, provenance=provenance,
                              training_scope=scope, training_augmentation=config['augmentation'],
                              parent_checkpoint_sha256=sha256(source), diagnostic_smoke_only=smoke)
            temporary = output / 'best.tmp.pt'
            torch.save(checkpoint, temporary)
            temporary.replace(output / 'best.pt')
            save_validation(output, ids, targets, probabilities, classes)
            write_json(output / 'selected_verification.json', verification)
        scheduler.step()
        print(f'{scope} epoch {epoch}: val={validation["val_accuracy"]:.4%}, '
              f'CE={validation["val_loss"]:.4f}, seconds={record["epoch_seconds"]:.1f}', flush=True)
    final_verification = frozen_verification(model, parent['state_dict'])
    digest = sha256(output / 'best.pt')
    (output / 'best.pt.sha256').write_text(f'{digest}  best.pt\n')
    result = json.loads((output / 'validation_metrics.json').read_text())
    selected = history[best_epoch - 1]
    result.update(scope=scope, best_epoch=best_epoch, epochs=training['epochs'],
                  val_loss=selected['val_loss'], initial_metrics=initial,
                  parent_checkpoint_sha256=sha256(source), checkpoint_sha256=digest,
                  final_frozen_verification=final_verification,
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  total_parameters=sum(p.numel() for p in model.parameters()),
                  paired_vs_parent=paired_comparison(parent_predictions, pd.read_csv(output / 'val_predictions.csv')),
                  diagnostic_smoke_only=smoke, device=str(device))
    del model, optimizer, scheduler, scaler
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif device.type == 'mps':
        torch.mps.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/convnext_augmented_finetune.yaml')
    parser.add_argument('--suite-id')
    parser.add_argument('--owner', required=True)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default=None)
    parser.add_argument('--scope', choices=('full', 'last-stage'))
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--accumulation-steps', type=int)
    parser.add_argument('--smoke', action='store_true', help='16 fitting/16 validation rows, one epoch; no registry score')
    parser.add_argument('--source-checkpoint')
    parser.add_argument('--source-sha256')
    parser.add_argument('--reference-run')
    args = parser.parse_args()
    config = load_config(args.config)
    training, experiment = config['training'], config['experiment']
    for key in ('device', 'batch_size', 'accumulation_steps', 'scope'):
        value = getattr(args, key)
        if value is not None:
            training[key] = value
    overrides = (args.source_checkpoint, args.source_sha256, args.reference_run)
    if any(overrides):
        if not all(overrides):
            parser.error('An alternative parent requires --source-checkpoint, --source-sha256 and --reference-run')
        experiment.update(source_checkpoint=args.source_checkpoint, source_checkpoint_sha256=args.source_sha256,
                          reference_run=args.reference_run)
    suite_id = args.suite_id or experiment['suite_id']
    if not re.fullmatch(r'[A-Za-z0-9_-]+', suite_id):
        parser.error('Invalid suite ID')
    if training['batch_size'] < 1 or training['accumulation_steps'] < 1 or training['epochs'] < 1:
        parser.error('Batch, accumulation and epoch counts must be positive')
    if not 0 <= training['label_smoothing'] < 1 or training['scope'] not in ('full', 'last-stage'):
        parser.error('Invalid smoothing or adaptation scope')
    if args.smoke:
        training.update(epochs=1, batch_size=min(training['batch_size'], 2), accumulation_steps=2)
    config['diagnostic_smoke_only'] = args.smoke
    experiment['suite_id'] = suite_id
    modes = ('head-control', training['scope'])
    run_ids = [f'{suite_id}-{mode}' for mode in modes]
    note = ROOT / 'experiments/notes' / f'{suite_id}.md'
    if not args.smoke and not note.is_file():
        parser.error(f'Create the pre-run suite note first: {note}')
    existing = pd.read_csv(ROOT / 'experiments/results.csv')['run_id'].tolist()
    if set(run_ids) & set(existing):
        parser.error('A run ID is already registered')
    source = repo_path(experiment['source_checkpoint'])
    if not source.is_file() or sha256(source) != experiment['source_checkpoint_sha256']:
        parser.error('Missing/mismatched parent weights. See docs/GPU_HANDOFF.md for transfer or rebuild instructions.')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    device = choose_device(training['device'])
    torch.set_num_threads(training['cpu_threads'])
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    provenance = git_state()
    output = ROOT / 'outputs' / (f'smoke-{suite_id}' if args.smoke else suite_id)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'config.json', config)
    write_json(output / 'git.json', provenance)
    write_json(output / 'environment.json', {'python': sys.version, 'torch': str(torch.__version__),
               'device': str(device), 'cuda_runtime': torch.version.cuda,
               'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
               'command': sys.argv, 'amp_used': device.type == 'cuda' and training['cuda_amp']})
    (output / 'environment.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    results = []
    for mode, run_id in zip(modes, run_ids):
        directory = output / run_id
        directory.mkdir()
        resolved = {**config, 'condition': mode}
        write_json(directory / 'config.json', resolved)
        row = dict(run_id=run_id, date=datetime.now(ZoneInfo('America/New_York')).date().isoformat(),
                   owner=args.owner, decision_id=experiment['decision_id'], hypothesis=experiment['hypothesis'],
                   reference_run=experiment['reference_run'], status='failed', code_commit=provenance['commit'],
                   dirty_worktree=provenance['dirty'], config_path=str((directory / 'config.json').relative_to(ROOT)),
                   split_metadata_path=str(repo_path(config['data']['split_directory']).relative_to(ROOT) / 'metadata.json'),
                   seed=training['seed'], architecture=experiment.get('source_architecture', 'convnext_base'),
                   pretrained_source=experiment.get('source_identifier', 'convnext_base.fb_in22k_ft_in1k'), artifacts_path=str(directory.relative_to(ROOT)),
                   notes_path=str(note.relative_to(ROOT)))
        started = time.perf_counter()
        try:
            metrics = run_condition(resolved, mode, directory, device, provenance, args.smoke)
            metrics.update(run_id=run_id, train_minutes=(time.perf_counter() - started) / 60)
            write_json(directory / 'metrics.json', metrics)
            row.update(status='completed', val_accuracy=metrics['val_accuracy'], val_examples=metrics['val_examples'],
                       train_minutes=metrics['train_minutes'])
        except Exception:
            (directory / 'failure.txt').write_text(traceback.format_exc())
            if not args.smoke:
                append_result(row)
            raise
        if not args.smoke:
            append_result(row)
        results.append(metrics)
    histories = [pd.read_csv(output / name / 'history.csv') for name in run_ids]
    for field in ('train_order_sha256', 'augmented_inputs_sha256'):
        if histories[0][field].tolist() != histories[1][field].tolist():
            raise ValueError(f'Matched conditions differ: {field}')
    initial = [pd.read_csv(output / name / 'parent_validation/val_predictions.csv') for name in run_ids]
    if initial[0]['pred_label'].tolist() != initial[1]['pred_label'].tolist():
        raise ValueError('Conditions do not share identical initial parent predictions')
    comparison = paired_comparison(pd.read_csv(output / run_ids[0] / 'val_predictions.csv'),
                                   pd.read_csv(output / run_ids[1] / 'val_predictions.csv'))
    write_json(output / 'summary.json', {'runs': results, 'adaptation_vs_control': comparison,
               'same_input_hashes_all_epochs': True, 'diagnostic_smoke_only': args.smoke,
               'note': 'Smoke diagnostics are not validation performance; full CUDA recipe has not run locally' if args.smoke else
                       'Repeated validation/model selection; fresh-split confirmation still needed'})
    print(json.dumps({'output': str(output), 'smoke_only': args.smoke,
                     'runs': [{k: m[k] for k in ('scope', 'val_accuracy', 'best_epoch', 'trainable_parameters')} for m in results],
                     'same_input_hashes_all_epochs': True}, indent=2))


if __name__ == '__main__':
    main()
