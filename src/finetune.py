"""E012: matched five-epoch head continuation versus layer4 fine-tuning."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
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
from torch.utils.data import DataLoader
import torchvision
from tqdm import tqdm

from .common import (ROOT, choose_device, git_state, load_config, repo_path,
                     seed_everything, sha256, write_json)
from .dataset import SceneDataset, load_training_records
from .evaluate import predict_probabilities, save_validation
from .models import baseline_weights, load_checkpoint
from .preprocessing import make_preprocessing
from .regularization import paired_comparison
from .train import append_result


def configure_trainable_scope(model, adapt_layer4, head_lr, layer4_lr):
    """Eval-mode encoder freezes BN statistics, while requires_grad controls fitting."""
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith('head.') or
                                 (adapt_layer4 and name.startswith('encoder.layer4.')))
    model.eval()
    model.head.train()
    groups = [{'params': list(model.head.parameters()), 'lr': head_lr}]
    if adapt_layer4:
        groups.append({'params': list(model.encoder.layer4.parameters()), 'lr': layer4_lr})
    return groups


def check_frozen_state(model, reference, trainable_names):
    """All nontrainable parameters and all buffers must retain their initial values."""
    checked = 0
    changed = []
    for name, value in model.state_dict().items():
        equal = torch.equal(value.detach().cpu(), reference[name])
        if name not in trainable_names:
            if not equal:
                raise ValueError(f'Frozen parameter or buffer changed: {name}')
            checked += 1
        elif not equal:
            changed.append(name)
    return {'frozen_tensors_verified': checked, 'changed_trainable_tensors': changed}


def train_epoch(model, loader, optimizer, device, description):
    # Do not call model.train(): encoder BatchNorm must stay in evaluation mode.
    model.eval()
    model.head.train()
    loss_fn = nn.CrossEntropyLoss()
    total_loss, total_correct, count = 0., 0, 0
    order = hashlib.sha256()
    for images, labels, ids in tqdm(loader, desc=description, mininterval=5):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = loss_fn(logits, labels)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite training loss')
        loss.backward()
        optimizer.step()
        size = len(labels)
        total_loss += float(loss.detach()) * size
        total_correct += int((logits.detach().argmax(1) == labels).sum())
        count += size
        for identifier in ids:
            order.update((identifier + '\n').encode())
    return {'train_online_loss': total_loss / count,
            'train_online_accuracy': total_correct / count,
            'train_order_sha256': order.hexdigest()}


@torch.inference_mode()
def validation_pass(model, loader, device):
    ids, targets, probabilities = predict_probabilities(model, loader, device)
    if not np.isfinite(probabilities).all():
        raise ValueError('Non-finite validation probabilities')
    correct = int((probabilities.argmax(1) == targets).sum())
    loss = float(-np.log(np.clip(probabilities[np.arange(len(targets)), targets],
                                 np.finfo(np.float32).tiny, 1.)).mean())
    return ids, targets, probabilities, {'val_accuracy': correct / len(targets),
                                       'val_loss': loss, 'correct': correct}


def run_condition(config, mode, output, device, provenance, reference_predictions):
    training = config['training']
    seed_everything(training['seed'])
    torch.set_num_threads(training['cpu_threads'])
    data_dir, split_dir = repo_path(config['data']['directory']), repo_path(config['data']['split_directory'])
    fit, val, classes, split_metadata = load_training_records(data_dir, split_dir)
    checkpoint_path = repo_path(config['experiment']['source_checkpoint'])
    if sha256(checkpoint_path) != config['experiment']['source_checkpoint_sha256']:
        raise ValueError('Source checkpoint hash changed')
    model, transform, parent = load_checkpoint(checkpoint_path, device)
    if (parent['architecture'] != 'resnet50' or parent['classes'] != classes or
        parent['split_metadata'] != split_metadata):
        raise ValueError('Source model class order or split differs')
    _, policy = make_preprocessing('pretrained_weights_transforms', baseline_weights(parent['pretrained_weights']))
    if parent.get('preprocessing', policy) != policy:
        raise ValueError('This experiment requires the E001 center-crop input policy')
    mapping = {name: i for i, name in enumerate(classes)}
    if reference_predictions['id'].tolist() != val['id'].tolist():
        raise ValueError('Reference prediction IDs differ from validation order')
    if reference_predictions['true_label'].tolist() != val['label'].tolist():
        raise ValueError('Reference true labels differ')
    train_set = SceneDataset(fit, data_dir / 'images', classes, transform)
    val_set = SceneDataset(val, data_dir / 'images', classes, transform)
    generator = torch.Generator().manual_seed(training['seed'])
    fit_loader = DataLoader(train_set, batch_size=training['batch_size'], shuffle=True,
                            generator=generator, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=training['batch_size'], shuffle=False,
                            generator=torch.Generator().manual_seed(training['seed']), num_workers=0)
    adapt = mode == 'layer4'
    groups = configure_trainable_scope(model, adapt, training['head_lr'], training['layer4_lr'])
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    write_json(output / 'trainable_parameters.json', sorted(trainable))
    write_json(output / 'class_order.json', classes)
    write_json(output / 'split_metadata.json', split_metadata)
    optimizer = torch.optim.AdamW(groups, weight_decay=training['weight_decay'])
    ids, targets, initial_probs, initial_metrics = validation_pass(model, val_loader, device)
    if ([classes[i] for i in initial_probs.argmax(1)] != reference_predictions['pred_label'].tolist() or
        not np.array_equal(targets, val['label'].map(mapping).to_numpy())):
        raise ValueError('Initial model does not reproduce E001 validation labels')
    write_json(output / 'initial_metrics.json', initial_metrics)
    history, best_accuracy, best_epoch, best_state = [], -1., None, None
    for epoch in range(1, training['epochs'] + 1):
        start = time.perf_counter()
        online = train_epoch(model, fit_loader, optimizer, device,
                             f'{mode} epoch {epoch}/{training["epochs"]}')
        _, _, _, val_metrics = validation_pass(model, val_loader, device)
        record = {'epoch': epoch, **online, **val_metrics,
                  'epoch_seconds': time.perf_counter() - start}
        history.append(record)
        pd.DataFrame(history).to_csv(output / 'history.csv', index=False)
        if val_metrics['val_accuracy'] > best_accuracy:
            best_accuracy, best_epoch = val_metrics['val_accuracy'], epoch
            best_state = {name: value.detach().cpu().clone()
                          for name, value in model.state_dict().items()}
        print(f"{mode} epoch {epoch}: online train={online['train_online_accuracy']:.4%}, "
              f"val={val_metrics['val_accuracy']:.4%}, loss={val_metrics['val_loss']:.4f}, "
              f"seconds={record['epoch_seconds']:.1f}", flush=True)
    final_verification = check_frozen_state(model, parent['state_dict'], trainable)
    model.load_state_dict(best_state)
    selected_verification = check_frozen_state(model, parent['state_dict'], trainable)
    if not any(n.startswith('head.') for n in selected_verification['changed_trainable_tensors']):
        raise ValueError('Selected checkpoint did not update the head')
    if adapt and not any(n.startswith('encoder.layer4.') for n in selected_verification['changed_trainable_tensors']):
        raise ValueError('Selected treatment checkpoint did not update layer4')
    ids, targets, probabilities, selected = validation_pass(model, val_loader, device)
    metrics = save_validation(output, ids, targets, probabilities, classes)
    # Full selected-checkpoint fitting accuracy is distinct from online epoch metrics.
    fit_eval = DataLoader(train_set, batch_size=training['batch_size'], shuffle=False, num_workers=0)
    _, fit_targets, fit_probabilities, fit_metrics = validation_pass(model, fit_eval, device)
    metrics.update(train_accuracy=fit_metrics['val_accuracy'], train_loss=fit_metrics['val_loss'])
    checkpoint = {key: value for key, value in parent.items() if key != 'state_dict'}
    checkpoint.update(state_dict=best_state, config=config, best_epoch=best_epoch,
                      provenance=provenance, preprocessing=policy,
                      training_scope=mode, parent_checkpoint_sha256=sha256(checkpoint_path))
    torch.save(checkpoint, output / 'best.pt')
    digest = sha256(output / 'best.pt')
    (output / 'best.pt.sha256').write_text(f'{digest}  best.pt\n')
    paired = paired_comparison(reference_predictions, pd.read_csv(output / 'val_predictions.csv'),
                               resamples=2000, seed=training['seed'])
    metrics.update(mode=mode, best_epoch=best_epoch, epochs=training['epochs'],
                   val_loss=selected['val_loss'], checkpoint_sha256=digest,
                   source_checkpoint_sha256=sha256(checkpoint_path), device=str(device),
                   preprocessing=policy, paired_vs_E001=paired,
                   initial_metrics=initial_metrics,
                   final_frozen_verification=final_verification,
                   selected_frozen_verification=selected_verification)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/finetune_lastblock.yaml')
    parser.add_argument('--owner', default='unspecified (see run note)')
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'))
    args = parser.parse_args()
    config = load_config(args.config)
    if args.device:
        config['training']['device'] = args.device
    experiment, training = config['experiment'], config['training']
    suite_id = experiment['suite_id']
    if not re.fullmatch(r'[A-Za-z0-9_-]+', suite_id):
        parser.error('Invalid suite ID')
    if (training['epochs'] != 5 or training['batch_size'] != 16 or
        training['optimizer'] != 'AdamW' or training['augmentation'] != 'none' or
        training['batchnorm_running_statistics'] != 'frozen'):
        parser.error('This runner implements the documented five-epoch controlled recipe')
    modes = ('head-control', 'layer4')
    run_ids = [f'{suite_id}-{mode}' for mode in modes]
    note = repo_path(experiment['note'])
    if not note.is_file():
        parser.error('Create the pre-run suite note first')
    with (ROOT / 'experiments/results.csv').open(newline='') as stream:
        existing = {row['run_id'] for row in csv.DictReader(stream)}
    if existing.intersection(run_ids):
        parser.error('A run ID already exists; reserve a new suite ID')
    output = ROOT / 'outputs' / suite_id
    if output.exists():
        parser.error('Suite output already exists; reserve a new suite ID')
    source = repo_path(experiment['source_checkpoint'])
    if sha256(source) != experiment['source_checkpoint_sha256']:
        parser.error('Pinned source checkpoint differs')
    provenance = git_state()
    reference = pd.read_csv(repo_path(experiment['reference_predictions']))
    output.mkdir(parents=True)
    write_json(output / 'config.json', config)
    write_json(output / 'git.json', provenance)
    (output / 'environment.txt').write_text(subprocess.check_output(
        [sys.executable, '-m', 'pip', 'freeze'], text=True))
    write_json(output / 'environment.json', {
        'python': sys.version, 'platform': platform.platform(), 'torch': str(torch.__version__),
        'torchvision': str(torchvision.__version__), 'command': sys.argv,
    })
    device = choose_device(training['device'])
    print(f'Device: {device}; epochs=5; BN statistics frozen; same E001 warm start', flush=True)
    results = []
    for mode, run_id in zip(modes, run_ids):
        run_output = output / run_id
        run_output.mkdir()
        resolved = {**config, 'condition': mode}
        write_json(run_output / 'config.json', resolved)
        row = {
            'run_id': run_id, 'date': datetime.now(ZoneInfo('America/New_York')).date().isoformat(),
            'owner': args.owner, 'decision_id': 'D-E012',
            'hypothesis': 'Adapting layer4 improves over matched head-only continuation',
            'reference_run': experiment['reference_run'], 'status': 'failed',
            'code_commit': provenance['commit'], 'dirty_worktree': provenance['dirty'],
            'config_path': str((run_output / 'config.json').relative_to(ROOT)),
            'split_metadata_path': 'splits/metadata.json', 'seed': training['seed'],
            'architecture': 'resnet50', 'pretrained_source': 'ResNet50_Weights.IMAGENET1K_V2',
            'val_accuracy': '', 'val_examples': '', 'train_minutes': '',
            'artifacts_path': str(run_output.relative_to(ROOT)), 'notes_path': experiment['note'],
        }
        started = time.perf_counter()
        try:
            metrics = run_condition(resolved, mode, run_output, device, provenance, reference)
            metrics.update(run_id=run_id, train_minutes=(time.perf_counter() - started) / 60)
            write_json(run_output / 'metrics.json', metrics)
            row.update(status='completed', val_accuracy=metrics['val_accuracy'],
                       val_examples=metrics['val_examples'], train_minutes=metrics['train_minutes'])
        except Exception:
            (run_output / 'failure.txt').write_text(traceback.format_exc())
            append_result(row)
            raise
        append_result(row)
        results.append(metrics)
        print(f"Completed {mode}: {metrics['val_accuracy']:.4%} at epoch {metrics['best_epoch']}", flush=True)
    histories = [pd.read_csv(output / run_id / 'history.csv') for run_id in run_ids]
    if histories[0]['train_order_sha256'].tolist() != histories[1]['train_order_sha256'].tolist():
        raise ValueError('Conditions saw different shuffled image orders')
    control = pd.read_csv(output / run_ids[0] / 'val_predictions.csv')
    treatment = pd.read_csv(output / run_ids[1] / 'val_predictions.csv')
    comparison = paired_comparison(control, treatment, resamples=2000, seed=training['seed'])
    write_json(output / 'summary.json', {
        'runs': results, 'layer4_vs_head_control': comparison,
        'same_training_order_all_epochs': True, 'code_commit': provenance['commit'],
        'dirty_worktree_at_suite_launch': provenance['dirty'],
        'source_checkpoint_sha256': experiment['source_checkpoint_sha256'],
        'reference_run': experiment['reference_run'],
    })
    print(json.dumps({'runs': [{k: row[k] for k in ('mode', 'val_accuracy', 'best_epoch', 'val_loss', 'train_minutes')}
                              for row in results], 'layer4_vs_control': comparison}, indent=2), flush=True)


if __name__ == '__main__':
    main()
