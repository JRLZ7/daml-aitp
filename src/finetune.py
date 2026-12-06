"""Independent ConvNeXt head training and final-stage fine-tuning on the shared split."""

import argparse
import copy
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm import tqdm

from .common import (ROOT, choose_device, git_state, load_config, repo_path,
                     seed_everything, sha256, write_json)
from .dataset import SceneDataset, load_training_records
from .evaluate import predict_probabilities, save_validation
from .models import load_checkpoint
from .timm_models import prepare_model, state_digest
from .train import append_result


def check_run_available(run_id):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', run_id):
        raise ValueError('Invalid run ID')
    if not (ROOT / 'experiments/notes' / f'{run_id}.md').is_file():
        raise ValueError('Create a pre-run note first')
    with (ROOT / 'experiments/results.csv').open(newline='') as stream:
        if any(row['run_id'] == run_id for row in csv.DictReader(stream)):
            raise ValueError('Run ID already recorded')
    if (ROOT / 'outputs' / run_id).exists():
        raise ValueError('Run output already exists')


def snapshot_sources(output):
    """Preserve untracked source too; a dirty git diff alone omits new modules."""
    destination = output / 'source_snapshot'
    hashes = {}
    for path in Path(__file__).parent.glob('*.py'):
        relative = Path('src') / path.name
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[relative.as_posix()] = sha256(path)
    catalog = Path(__file__).resolve().parents[1] / 'configs/backbone_sources.json'
    if catalog.exists():
        target = destination / 'configs/backbone_sources.json'
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(catalog, target)
        hashes['configs/backbone_sources.json'] = sha256(catalog)
    write_json(destination / 'sha256.json', hashes)


def reserve_run(run_id):
    check_run_available(run_id)
    provenance = git_state()
    output = ROOT / 'outputs' / run_id
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'git.json', provenance)
    return output, provenance


def result_row(run_id, owner, provenance, architecture, source, decision):
    return dict(run_id=run_id, date=datetime.now(ZoneInfo('America/New_York')).date().isoformat(),
                owner=owner, decision_id=decision,
                hypothesis='Improve on E013 using a predeclared ensemble or final-stage adaptation',
                reference_run='E013-convnext-frozen-v1', status='failed',
                code_commit=provenance['commit'], dirty_worktree=provenance['dirty'],
                config_path=f'outputs/{run_id}/config.json', split_metadata_path='splits/metadata.json',
                seed=42, architecture=architecture, pretrained_source=source,
                val_accuracy='', val_examples='', train_minutes='',
                artifacts_path=f'outputs/{run_id}', notes_path=f'experiments/notes/{run_id}.md')


def frozen_prefix(encoder):
    # These modules retain their original names in the standalone checkpoint.
    return nn.Sequential(encoder.stem, *list(encoder.stages.children())[:-1])


def cached_logits(model, activations):
    features = model.encoder.stages[-1](activations)
    features = model.encoder.norm_pre(features)
    return model.head(model.encoder.forward_head(features))


def configure_final_stage(model):
    model.eval().requires_grad_(False)
    model.encoder.stages[-1].requires_grad_(True)
    model.head.requires_grad_(True)
    return [name for name, parameter in model.named_parameters() if parameter.requires_grad]


class ActivationDataset(Dataset):
    def __init__(self, path, targets):
        self.values = np.load(path, mmap_mode='r')
        self.targets = targets

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        # Copy read-only mapped storage before passing it to PyTorch.
        return torch.from_numpy(self.values[index].copy()), self.targets[index]

    def close(self):
        self.values._mmap.close()


@torch.no_grad()
def cache_split(model, loader, output, name, device):
    model.eval()
    prefix = frozen_prefix(model.encoder).eval()
    pooled, labels, ids = [], [], []
    mapped = None
    offset = 0
    for images, targets, identifiers in tqdm(loader, desc=f'Cache {name}', mininterval=5):
        activations = prefix(images.to(device))
        if mapped is None:
            mapped = np.lib.format.open_memmap(
                output / f'{name}_activations.npy', mode='w+', dtype=np.float32,
                shape=(len(loader.dataset), *activations.shape[1:]))
            # Verify this decomposition before trusting the cached training path.
            direct = model(images.to(device))
            indirect = cached_logits(model, activations)
            torch.testing.assert_close(direct, indirect, rtol=1e-5, atol=1e-6)
        end = offset + len(targets)
        mapped[offset:end] = activations.cpu().float().numpy()
        features = model.encoder.forward_head(model.encoder.norm_pre(model.encoder.stages[-1](activations)))
        pooled.append(features.cpu())
        labels.append(targets)
        ids.extend(identifiers)
        offset = end
    if mapped is None or offset != len(loader.dataset):
        raise ValueError('Incomplete activation cache')
    mapped.flush()
    return torch.cat(pooled), torch.cat(labels), ids


@torch.inference_mode()
def evaluate_cached(model, loader, device):
    model.eval()
    probabilities, targets = [], []
    for activations, labels in loader:
        probabilities.append(cached_logits(model, activations.to(device)).softmax(1).cpu())
        targets.append(labels)
    return torch.cat(probabilities).numpy(), torch.cat(targets).numpy()


def warmup_head(model, batches, config):
    training = config['training']
    seed = config['project']['seed']
    x_fit, y_fit, _ = batches['train']
    x_val, y_val, _ = batches['validation']
    model.cpu()
    torch.manual_seed(seed)
    model.head.reset_parameters()
    optimizer = torch.optim.AdamW(model.head.parameters(),
                                 lr=training['warmup_learning_rate'],
                                 weight_decay=training['warmup_weight_decay'])
    loader = DataLoader(TensorDataset(x_fit, y_fit), batch_size=training['head_batch_size'],
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    best, best_epoch, state, history = -1., 0, None, []
    for epoch in range(1, training['warmup_epochs'] + 1):
        model.head.train()
        for features, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model.head(features), labels).backward()
            optimizer.step()
        model.head.eval()
        with torch.no_grad():
            logits = model.head(x_val)
            accuracy = float((logits.argmax(1) == y_val).float().mean())
            loss = float(nn.functional.cross_entropy(logits, y_val))
        history.append(dict(epoch=epoch, val_accuracy=accuracy, val_loss=loss))
        if accuracy > best:
            best, best_epoch, state = accuracy, epoch, copy.deepcopy(model.head.state_dict())
        print(f'Frozen head {epoch}/{training["warmup_epochs"]}: val={accuracy:.6f}', flush=True)
    model.head.load_state_dict(state)
    with torch.no_grad():
        probabilities = model.head(x_val).softmax(1).numpy()
    return probabilities, best_epoch, history


def save_checkpoint(model, output, config, provenance, classes, metadata, source, policy, epoch):
    checkpoint = dict(format_version=1, architecture='convnext_base', classes=classes,
                      pretrained_weights=config['model']['pretrained_weights'],
                      pretrained_source=source, preprocessing=policy,
                      state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                      config=config, split_metadata=metadata, provenance=provenance,
                      best_epoch=epoch)
    temporary = output / 'best.pending.pt'
    torch.save(checkpoint, temporary)
    temporary.replace(output / 'best.pt')
    digest = sha256(output / 'best.pt')
    (output / 'best.pt.sha256').write_text(f'{digest}  best.pt\n')
    return digest


def run(config, output, provenance, owner, run_id):
    seed_everything(config['project']['seed'])
    training = config['training']
    for key in ('epochs', 'warmup_epochs', 'head_batch_size', 'cpu_threads'):
        if training[key] < 1:
            raise ValueError(f'{key} must be positive')
    if config['model'] != {'architecture': 'convnext_base',
                            'pretrained_weights': 'convnext_base.fb_in22k_ft_in1k',
                            'preprocessing': 'timm_published_eval'}:
        raise ValueError('This recipe supports only the pinned ConvNeXt published input policy')
    torch.set_num_threads(training['cpu_threads'])
    device = choose_device(training['device'])
    fit, val, classes, metadata = load_training_records(
        repo_path(config['data']['directory']), repo_path(config['data']['split_directory']))
    model, transform, policy, source = prepare_model(config['model']['pretrained_weights'], len(classes))
    model.eval().requires_grad_(False).to(device)
    model.head.requires_grad_(True)
    prefix_before = state_digest(frozen_prefix(model.encoder))
    stage_before = state_digest(model.encoder.stages[-1])
    for name, value in [('pretrained_source', source), ('preprocessing', policy),
                        ('class_order', classes), ('split_metadata', metadata)]:
        write_json(output / f'{name}.json', value)
    batches = {}
    for name, records in [('train', fit), ('validation', val)]:
        dataset = SceneDataset(records, repo_path(config['data']['directory']) / 'images', classes, transform)
        loader = DataLoader(dataset, batch_size=config['data']['batch_size'], shuffle=False,
                            num_workers=config['data']['num_workers'])
        batches[name] = cache_split(model, loader, output, name, device)
        torch.save(batches[name], output / f'{name}_pooled.pt')
    write_json(output / 'activation_cache.json', {
        'dtype': 'float32', 'boundary': 'after stem and stages 0-2',
        'frozen_prefix_sha256': prefix_before, 'pretrained_source': source,
        'preprocessing': policy, 'split_metadata': metadata, 'classes': classes,
        'splits': {name: {'ids': batch[2], 'targets': batch[1].tolist()} for name, batch in batches.items()}})
    control_started = time.perf_counter()
    probabilities, epoch, history = warmup_head(model, batches, config)
    control_output, control_provenance = reserve_run(run_id + '-control')
    control_row = result_row(run_id + '-control', owner, control_provenance,
                             'convnext_base', source['identifier'], 'D-E015')
    control_row['reference_run'] = 'E013-convnext-frozen-v1'
    write_json(control_output / 'config.json', config)
    control_metrics = save_validation(control_output, val['id'].tolist(),
                                      batches['validation'][1].numpy(), probabilities, classes)
    digest = save_checkpoint(model, control_output, config, provenance, classes, metadata, source, policy, epoch)
    pd.DataFrame(history).to_csv(control_output / 'history.csv', index=False)
    write_json(control_output / 'metrics.json', {**control_metrics, 'best_epoch': epoch,
                                              'checkpoint_sha256': digest,
                                              'parent_run': run_id})
    write_json(control_output / 'class_order.json', classes)
    write_json(control_output / 'split_metadata.json', metadata)
    # Both outputs were produced by this invocation/source, even if files changed during it.
    control_row.update(status='completed', code_commit=provenance['commit'],
                       dirty_worktree=provenance['dirty'], val_accuracy=control_metrics['val_accuracy'],
                       val_examples=len(val), train_minutes=(time.perf_counter() - control_started) / 60)
    append_result(control_row)
    model.to(device)
    trainable = configure_final_stage(model)
    write_json(output / 'trainable_parameters.json', trainable)
    optimizer = torch.optim.AdamW([
        {'params': model.encoder.stages[-1].parameters(), 'lr': training['encoder_learning_rate']},
        {'params': model.head.parameters(), 'lr': training['head_learning_rate']}],
        weight_decay=training['weight_decay'])
    datasets = {name: ActivationDataset(output / f'{name}_activations.npy', batch[1])
                for name, batch in batches.items()}
    loader = DataLoader(datasets['train'], batch_size=config['data']['batch_size'], shuffle=True,
                        generator=torch.Generator().manual_seed(config['project']['seed']), num_workers=0)
    validation_loader = DataLoader(datasets['validation'], batch_size=config['data']['batch_size'], num_workers=0)
    best, best_epoch, history = -1., 0, []
    try:
        for epoch in range(1, training['epochs'] + 1):
            model.eval()
            model.encoder.stages[-1].train()
            model.head.train()
            started, total_loss, seen = time.perf_counter(), 0., 0
            for activations, targets in tqdm(loader, desc=f'Fine-tune {epoch}/{training["epochs"]}', mininterval=10):
                optimizer.zero_grad(set_to_none=True)
                logits = cached_logits(model, activations.to(device))
                loss = nn.functional.cross_entropy(logits, targets.to(device))
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(targets)
                seen += len(targets)
            probabilities, targets = evaluate_cached(model, validation_loader, device)
            accuracy = float((probabilities.argmax(1) == targets).mean())
            record = dict(epoch=epoch, train_loss_online=total_loss / seen,
                          val_accuracy=accuracy, seconds=time.perf_counter() - started)
            history.append(record)
            pd.DataFrame(history).to_csv(output / 'history.csv', index=False)
            print(record, flush=True)
            if accuracy > best:
                best, best_epoch = accuracy, epoch
                save_checkpoint(model, output, config, provenance, classes, metadata, source, policy, epoch)
                save_validation(output, val['id'].tolist(), targets, probabilities, classes)
    finally:
        for dataset in datasets.values():
            dataset.close()
    if state_digest(frozen_prefix(model.encoder)) != prefix_before:
        raise ValueError('Frozen prefix changed')
    if state_digest(model.encoder.stages[-1]) == stage_before:
        raise ValueError('Trainable final stage did not change')
    del optimizer, model
    model, restored_transform, checkpoint = load_checkpoint(output / 'best.pt', device)
    # Full validation image reload is required, not just a cached-forward comparison.
    full_loader = DataLoader(SceneDataset(val, repo_path(config['data']['directory']) / 'images',
                                          classes, restored_transform),
                             batch_size=config['data']['batch_size'], num_workers=0)
    ids, targets, full = predict_probabilities(model, full_loader, device)
    saved = pd.read_csv(output / 'val_predictions.csv', dtype={'id': str})
    expected = saved[['p_' + label for label in classes]].to_numpy()
    if ids != saved['id'].tolist() or not np.array_equal(full.argmax(1), expected.argmax(1)):
        raise ValueError('Full-image reload labels differ')
    np.testing.assert_allclose(full, expected, rtol=0, atol=1e-5)
    prefix_after = state_digest(frozen_prefix(model.encoder))
    if prefix_after != prefix_before:
        raise ValueError('Selected checkpoint frozen prefix changed')
    metrics = json.loads((output / 'validation_metrics.json').read_text())
    control_correct = pd.read_csv(control_output / 'val_predictions.csv')['pred_label'].to_numpy() == val['label'].to_numpy()
    tuned_correct = expected.argmax(1) == targets
    metrics.update(best_epoch=best_epoch, control_accuracy=control_metrics['val_accuracy'],
                   corrected=int((~control_correct & tuned_correct).sum()),
                   regressed=int((control_correct & ~tuned_correct).sum()),
                   beats_historical_E013=metrics['correct'] > 947,
                   checkpoint_sha256=sha256(output / 'best.pt'),
                   frozen_prefix_unchanged=prefix_after == prefix_before,
                   full_image_reload_labels_match=True,
                   max_reload_probability_difference=float(np.abs(full - expected).max()))
    write_json(output / 'metrics.json', metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/convnext_finetune.yaml')
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--owner', required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    check_run_available(args.run_id + '-control')
    output, provenance = reserve_run(args.run_id)
    row = result_row(args.run_id, args.owner, provenance, config['model']['architecture'],
                     config['model']['pretrained_weights'], config['experiment']['decision_id'])
    row['seed'] = config['project']['seed']
    started = time.perf_counter()
    try:
        write_json(output / 'config.json', config)
        snapshot_sources(output)
        (output / 'environment.txt').write_text(subprocess.check_output(
            [sys.executable, '-m', 'pip', 'freeze'], text=True))
        metrics = run(config, output, provenance, args.owner, args.run_id)
        row.update(status='completed', val_accuracy=metrics['val_accuracy'], val_examples=metrics['val_examples'])
        print(metrics, flush=True)
    except Exception:
        (output / 'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        row['train_minutes'] = (time.perf_counter() - started) / 60
        append_result(row)


if __name__ == '__main__':
    main()
