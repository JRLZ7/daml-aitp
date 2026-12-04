"""Regularized final-stage training with one cached augmented view per image/epoch."""

import argparse
from contextlib import contextmanager
from functools import partial
from itertools import chain
import json
import math
import shutil
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .augmentation_cache import view_seed
from .augmented_predict import neural_image_views
from .common import load_config, repo_path, sha256, write_json
from .convnext_suffix import configure_suffix, evaluate_suffix, prefix_for_suffix, suffix_logits
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .finetune import (ActivationDataset, reserve_run, result_row, save_checkpoint, snapshot_sources)
from .models import load_checkpoint
from .regularization import paired_comparison
from .timm_models import state_digest
from .train import append_result
from .training_state import restore_epoch_state, save_epoch_state


class MultiViewActivations(Dataset):
    def __init__(self, paths, targets, ids, seed):
        self.arrays = []
        try:
            self.arrays = [np.load(path, mmap_mode='r') for path in paths]
            if (not self.arrays or len(ids) != len(targets) or
                    any(array.dtype != np.float32 or array.shape != self.arrays[0].shape or
                        len(array) != len(targets) for array in self.arrays)):
                raise ValueError('Fitting view storage shapes/dtypes differ')
            self.targets = targets
            self.offsets = np.asarray([view_seed(seed, 'training_view_offset', identifier) % len(paths)
                                       for identifier in ids])
            self.epoch = 0
        except Exception:
            self.close()
            raise

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        view = (int(self.offsets[index]) + self.epoch) % len(self.arrays)
        return torch.from_numpy(self.arrays[view][index].copy()), self.targets[index]

    def close(self):
        for array in self.arrays:
            array._mmap.close()
        self.arrays = []


class TrainableEMA:
    def __init__(self, model, decay):
        if not 0 < decay < 1:
            raise ValueError('EMA decay must lie between zero and one')
        self.decay = decay
        self.values = {name: parameter.detach().clone() for name, parameter in model.named_parameters()
                       if parameter.requires_grad}

    @torch.no_grad()
    def update(self, model):
        parameters = dict(model.named_parameters())
        for name, value in self.values.items():
            value.lerp_(parameters[name].detach(), 1-self.decay)

    @contextmanager
    def apply(self, model):
        parameters = dict(model.named_parameters())
        backup = {name: parameters[name].detach().clone() for name in self.values}
        with torch.no_grad():
            for name, value in self.values.items():
                parameters[name].copy_(value)
        try:
            yield
        finally:
            with torch.no_grad():
                for name, value in backup.items():
                    parameters[name].copy_(value)


def mix_training_batch(activations, labels, alpha, rng):
    """Interpolate fitting rows without changing the caller's tensors or RNG."""
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('Mixup alpha must be finite and positive')
    coefficient = float(rng.beta(alpha, alpha))
    permutation = torch.as_tensor(rng.permutation(len(labels)), device=labels.device)
    mixed = coefficient * activations + (1-coefficient) * activations[permutation]
    return mixed, labels[permutation], coefficient


def validate_cache_initialization(cache, initial_path, source_config, prefix_hash):
    """Allow a changed trainable tail only when identical cache provenance is pinned."""
    initial_hash = sha256(initial_path)
    if source_config.get('expected_checkpoint_sha256', initial_hash) != initial_hash:
        raise ValueError('Initial checkpoint differs from explicitly pinned weights')
    if not cache['complete']:
        raise ValueError('Augmentation cache is incomplete')
    if cache['initial_checkpoint_sha256'] != initial_hash:
        if (source_config.get('allow_equivalent_frozen_prefix') is not True or
                source_config.get('cache_producer_checkpoint_sha256') != cache['initial_checkpoint_sha256']):
            raise ValueError('Augmentation cache does not match initial checkpoint')
    if prefix_hash != cache['frozen_prefix_sha256']:
        raise ValueError('Initial prefix differs from augmentation producer')


def assert_frozen_state(initial, selected, allowed_names=None):
    if initial.keys() != selected.keys():
        raise ValueError('Selected checkpoint state keys differ')
    changed = [name for name in initial if not torch.equal(initial[name], selected[name])]
    forbidden = [name for name in changed if (name not in allowed_names if allowed_names is not None else
                                              not name.startswith(('encoder.stages.3.', 'head.')))]
    if forbidden:
        raise ValueError(f'Frozen state changed: {forbidden[:5]}')
    return {'all_other_tensors_unchanged': True,
            'changed_stage2_tensors': sum(name.startswith('encoder.stages.2.') for name in changed),
            'changed_final_stage_tensors': sum(name.startswith('encoder.stages.3.') for name in changed),
            'changed_scene_head_tensors': sum(name.startswith('head.') for name in changed)}


def run(config, output, provenance):
    training = config['training']
    resume_spec = config.get('resume_state')
    if resume_spec and config.get('selected_recovery'):
        raise ValueError('Exact restart and selected-only recovery are separate modes')
    stage2_blocks = training.get('stage2_trainable_blocks', 0)
    evaluate_cached = partial(evaluate_suffix, count=stage2_blocks)
    mixup_alpha = training.get('mixup_alpha', 0.)
    if not math.isfinite(mixup_alpha) or mixup_alpha < 0:
        raise ValueError('Mixup alpha must be finite and nonnegative')
    if (min(training['epochs'], config['data']['batch_size'], training['cpu_threads']) < 1 or
            not 0 <= training['label_smoothing'] < 1 or not 0 < training['final_lr_factor'] <= 1):
        raise ValueError('Invalid augmented training recipe')
    torch.set_num_threads(training['cpu_threads'])
    torch.manual_seed(config['project']['seed'])
    write_json(output / 'environment.json', {'python': sys.version, 'device': 'cpu',
               'torch_threads': torch.get_num_threads(), 'capture_scope': 'before fitting',
               'packages': {name: version(name) for name in ['torch', 'torchvision', 'timm', 'numpy',
                            'pandas', 'scipy', 'scikit-learn', 'joblib', 'Pillow']}})
    (output / 'environment.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    fit, validation, classes, metadata = load_training_records(repo_path(config['data']['directory']),
                                                              repo_path(config['data']['split_directory']))
    initial_path = repo_path(config['source']['checkpoint'])
    cache_path = repo_path(config['source']['augmentation_cache']) / 'augmentation_cache.json'
    cache = json.loads(cache_path.read_text())
    model, _, initial = load_checkpoint(initial_path, torch.device('cpu'))
    prefix_hash = state_digest(prefix_for_suffix(model.encoder, stage2_blocks))
    validate_cache_initialization(cache, initial_path, config['source'], prefix_hash)
    if cache.get('stage2_trainable_blocks', 0) != stage2_blocks:
        raise ValueError('Augmentation cache boundary differs from training suffix')
    for key, value in [('classes', classes), ('split_metadata', metadata),
                       ('preprocessing', initial['preprocessing']), ('pretrained_source', initial['pretrained_source'])]:
        if cache[key] != value or initial.get(key, value) != value:
            raise ValueError(f'Augmentation cache/checkpoint {key} differs')
    if cache['augmentation'] != config['augmentation'] or cache['seed'] != config['project']['seed']:
        raise ValueError('Augmentation policy/seed differs')
    if len(cache['train_views']) != config['augmentation']['views'] + 1:
        raise ValueError('Incomplete fitting-view collection')
    targets = {}
    for name, records in [('train', fit), ('validation', validation)]:
        targets[name] = torch.tensor([classes.index(label) for label in records['label']])
        if (cache['splits'][name]['ids'] != records['id'].tolist() or
                cache['splits'][name]['targets'] != targets[name].tolist()):
            raise ValueError('Cached fitting/validation rows differ from committed split')
    old_path = repo_path(config['inference']['old_ensemble_predictions'])
    old_fresh_path = old_path.parent.parent / 'full-image-recheck' / old_path.parent.name / 'val_predictions.csv'
    old_verification_path = old_path.parent.parent / 'full-image-recheck/verification.json'
    old_verification = json.loads(old_verification_path.read_text())
    if not old_verification['both_ensemble_labels_match']:
        raise ValueError('Existing category ensemble is not image-verified')
    reference_inputs = {}
    reference_manifest_path = config['inference'].get('reference_manifest')
    if reference_manifest_path:
        from .context_voting import verified_center
        reference_manifest_path = repo_path(reference_manifest_path)
        mode = config['inference']['reference_mode']
        if (mode not in ('equal', 'weighted') or
                sha256(reference_manifest_path) != config['inference']['reference_manifest_sha256'] or
                old_path != reference_manifest_path.parent/mode/'val_predictions.csv'):
            raise ValueError('Pinned reference manifest/mode/prediction policy differs')
        base, _, _, reference_inputs = verified_center({
            'base_manifest': str(reference_manifest_path),
            'center_verification': str(old_verification_path),
            'center_probabilities': str(reference_manifest_path.parent/'full-image-recheck/member_probabilities.npz')},
            validation, classes, metadata)
        reference_inputs.update({str(repo_path(member['checkpoint'])): member['checkpoint_sha256'] for member in base['members']})
        if any(sha256(Path(path)) != digest for path, digest in reference_inputs.items()):
            raise ValueError('Pinned reference ensemble source changed')
    ids, old_targets, old_arrays = load_prediction_arrays([old_path], validation, classes)
    _, _, old_fresh_arrays = load_prediction_arrays([old_fresh_path], validation, classes)
    old, old_fresh = old_arrays[0], old_fresh_arrays[0]
    np.testing.assert_allclose(old, old_fresh, rtol=0, atol=1e-5)
    old_hash, old_fresh_hash = sha256(old_path), sha256(old_fresh_path)
    weight = config['inference']['new_tta_weight']
    if weight != .5:
        raise ValueError('Only predeclared equal mixing is supported')
    print('Verifying augmentation cache file hashes', flush=True)
    for path, expected_hash in cache['file_sha256'].items():
        if sha256(Path(path)) != expected_hash:
            raise ValueError(f'Activation storage hash differs: {path}')
    config['source']['checkpoint_sha256'] = sha256(initial_path)
    config['source']['cache_producer_checkpoint_sha256'] = cache['initial_checkpoint_sha256']
    config['source']['augmentation_manifest_sha256'] = sha256(cache_path)
    source, policy = initial['pretrained_source'], initial['preprocessing']
    del initial
    write_json(output / 'config.json', config)
    inputs = {str(initial_path): sha256(initial_path), str(cache_path): sha256(cache_path),
              str(old_path): old_hash, str(old_fresh_path): old_fresh_hash,
              str(old_verification_path): sha256(old_verification_path)}
    inputs.update(reference_inputs)
    write_json(output / 'input_sha256.json', inputs)
    write_json(output / 'requested_config.json', config)
    train_dataset = MultiViewActivations(cache['train_views'], targets['train'], fit['id'].tolist(), config['project']['seed'])
    center_dataset = ActivationDataset(cache['validation_views']['center'], targets['validation'])
    flip_dataset = ActivationDataset(cache['validation_views']['hflip'], targets['validation'])
    center_loader = DataLoader(center_dataset, batch_size=8, shuffle=False)
    flip_loader = DataLoader(flip_dataset, batch_size=8, shuffle=False)
    history, best_epoch, epochs_completed, best_source = [], 0, 0, 'initial'
    try:
        trainable = configure_suffix(model, stage2_blocks)
        ema = TrainableEMA(model, training['ema_decay'])
        write_json(output / 'trainable_parameters.json', trainable)
        initial_probabilities, y_val = evaluate_cached(model, center_loader, torch.device('cpu'))
        original = pd.read_csv(initial_path.parent / 'val_predictions.csv', dtype={'id': str})
        if original['id'].tolist() != validation['id'].tolist():
            raise ValueError('Initial checkpoint prediction IDs differ')
        expected_initial = original[['p_' + label for label in classes]].to_numpy()
        np.testing.assert_allclose(initial_probabilities, expected_initial, rtol=0, atol=1e-5)
        if not np.array_equal(initial_probabilities.argmax(1), expected_initial.argmax(1)):
            raise ValueError('Initial cached prediction labels differ')
        recovery = config.get('selected_recovery')
        initial_metrics = ({'correct': int((initial_probabilities.argmax(1) == y_val).sum()),
                            'val_accuracy': float((initial_probabilities.argmax(1) == y_val).mean())} if recovery else
                           save_validation(output, validation['id'].tolist(), y_val, initial_probabilities, classes))
        best = initial_metrics['val_accuracy']
        config['experiment']['selected_weight_source'] = 'initial'
        if recovery:
            recovered_path = repo_path(recovery['checkpoint'])
            if sha256(recovered_path) != recovery['checkpoint_sha256']:
                raise ValueError('Interrupted selected checkpoint changed')
            recovered = torch.load(recovered_path, map_location='cpu', weights_only=True, mmap=True)
            recovered_config = recovered['config']
            for section in ['training', 'augmentation', 'data', 'model']:
                if recovered_config[section] != config[section]:
                    raise ValueError('Interrupted training recipe differs')
            if (recovered['classes'] != classes or recovered['split_metadata'] != metadata or
                    recovered_config['source']['checkpoint_sha256'] != sha256(initial_path) or
                    recovered_config['source']['augmentation_manifest_sha256'] != sha256(cache_path)):
                raise ValueError('Interrupted checkpoint provenance differs')
            best_epoch = recovered['best_epoch']
            best_source = recovered_config['experiment']['selected_weight_source']
            epochs_completed = recovery['epochs_completed']
            shutil.copy2(recovered_path, output/'best.pt')
            write_json(output/'recovery.json', recovery)
            del recovered
        else:
            save_checkpoint(model, output, config, provenance, classes, metadata, source, policy, 0)
        groups = [
            {'params': model.encoder.stages[-1].parameters(), 'lr': training['encoder_learning_rate']},
            {'params': model.head.parameters(), 'lr': training['head_learning_rate']}]
        if stage2_blocks:
            groups.append({'params': chain(*(block.parameters() for block in
                           list(model.encoder.stages[2].blocks.children())[-stage2_blocks:])),
                           'lr': training['stage2_learning_rate']})
        optimizer = torch.optim.AdamW(groups, weight_decay=training['weight_decay'])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch:
            training['final_lr_factor'] + (1-training['final_lr_factor']) * (1+math.cos(math.pi*epoch/training['epochs']))/2)
        shuffle_generator = torch.Generator().manual_seed(config['project']['seed'])
        loader = DataLoader(train_dataset, batch_size=config['data']['batch_size'], shuffle=True,
                            generator=shuffle_generator, num_workers=0)
        criterion = nn.CrossEntropyLoss(label_smoothing=training['label_smoothing'])
        mixing_rng = np.random.default_rng(config['project']['seed'] + 34000)
        goal_correct = math.ceil(training['target_accuracy'] * len(validation))
        resume_from_epoch, first_epoch = 0, 1
        if resume_spec:
            restored = restore_epoch_state(resume_spec, output, model, optimizer, scheduler, ema,
                                           shuffle_generator, mixing_rng, config, inputs, prefix_hash)
            if state_digest(prefix_for_suffix(model.encoder, stage2_blocks)) != prefix_hash:
                raise ValueError('Restart raw model frozen prefix changed')
            history = restored['history']
            epochs_completed = resume_from_epoch = restored['epoch']
            best, best_epoch, best_source = restored['best_accuracy'], restored['best_epoch'], restored['best_weight_source']
            config['experiment']['selected_weight_source'] = best_source
            first_epoch = (training['epochs'] + 1 if restored['target_reached'] and training['stop_on_target'] else
                           epochs_completed + 1)
            write_json(output/'history.json', history)
            pd.DataFrame(history).to_csv(output/'history.csv', index=False)
            print({'resumed_from_epoch': resume_from_epoch, 'first_training_epoch': first_epoch}, flush=True)
        elif not recovery:
            save_epoch_state(output, model, optimizer, scheduler, ema, shuffle_generator, mixing_rng,
                             config, inputs, prefix_hash, history, best, best_epoch, best_source)
        print({'initial_correct': initial_metrics['correct'], 'target_correct': goal_correct,
               'train_views': len(cache['train_views']), 'max_epochs': training['epochs']}, flush=True)
        for epoch in ([] if recovery else range(first_epoch, training['epochs'] + 1)):
            started = time.perf_counter()
            train_dataset.set_epoch(epoch - 1)
            model.eval()  # Prefix stays fixed; augmentation is already in the caches.
            loss_sum, seen, fitting_correct = 0., 0, 0
            for activations, labels in loader:
                optimizer.zero_grad(set_to_none=True)
                if mixup_alpha:
                    activations, paired_labels, coefficient = mix_training_batch(activations, labels, mixup_alpha, mixing_rng)
                logits = suffix_logits(model, activations, stage2_blocks)
                if mixup_alpha:
                    loss = coefficient*criterion(logits, labels) + (1-coefficient)*criterion(logits, paired_labels)
                else:
                    loss = criterion(logits, labels)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite augmented training loss')
                loss.backward()
                optimizer.step()
                ema.update(model)
                loss_sum += float(loss.detach()) * len(labels)
                predictions = logits.detach().argmax(1)
                if mixup_alpha:
                    fitting_correct += float(coefficient*(predictions == labels).sum() +
                                             (1-coefficient)*(predictions == paired_labels).sum())
                else:
                    fitting_correct += int((predictions == labels).sum())
                seen += len(labels)
            if seen != len(fit):
                raise ValueError('Incomplete augmented fitting epoch')
            predicted, y_val = evaluate_cached(model, center_loader, torch.device('cpu'))
            raw_correct = int((predicted.argmax(1) == y_val).sum())
            if raw_correct/len(validation) > best:
                best, best_epoch, best_source = raw_correct/len(validation), epoch, 'raw'
                config['experiment']['selected_weight_source'] = best_source
                save_checkpoint(model, output, config, provenance, classes, metadata, source, policy, epoch)
                save_validation(output, validation['id'].tolist(), y_val, predicted, classes)
            with ema.apply(model):
                ema_probabilities, ema_targets = evaluate_cached(model, center_loader, torch.device('cpu'))
                if not np.array_equal(ema_targets, y_val):
                    raise ValueError('EMA validation targets differ')
                ema_correct = int((ema_probabilities.argmax(1) == y_val).sum())
                if ema_correct/len(validation) > best:
                    best, best_epoch, best_source = ema_correct/len(validation), epoch, 'ema'
                    config['experiment']['selected_weight_source'] = best_source
                    save_checkpoint(model, output, config, provenance, classes, metadata, source, policy, epoch)
                    save_validation(output, validation['id'].tolist(), y_val, ema_probabilities, classes)
            correct = max(raw_correct, ema_correct)
            accuracy_key = 'train_mixed_target_accuracy_online' if mixup_alpha else 'train_view_accuracy_online'
            record = {'epoch': epoch, 'train_smoothed_loss_online': loss_sum/seen,
                      accuracy_key: fitting_correct/seen,
                      'correct': correct, 'val_accuracy': correct/len(validation),
                      'raw_correct': raw_correct, 'ema_correct': ema_correct,
                      'selected_weight_source': best_source,
                      'stage_lr': optimizer.param_groups[0]['lr'], 'head_lr': optimizer.param_groups[1]['lr'],
                      'view_counts': np.bincount((train_dataset.offsets + epoch-1) % len(cache['train_views']),
                                                 minlength=len(cache['train_views'])).tolist(),
                      'seconds': time.perf_counter()-started}
            if stage2_blocks:
                record['stage2_lr'] = optimizer.param_groups[2]['lr']
            history.append(record)
            write_json(output / 'history.json', history)
            pd.DataFrame(history).to_csv(output / 'history.csv', index=False)
            epochs_completed = epoch
            print(record, flush=True)
            scheduler.step()
            save_epoch_state(output, model, optimizer, scheduler, ema, shuffle_generator, mixing_rng,
                             config, inputs, prefix_hash, history, best, best_epoch, best_source,
                             target_reached=correct >= goal_correct)
            if training['stop_on_target'] and correct >= goal_correct:
                print('Center-validation target reached; proceeding to full-image verification', flush=True)
                break
        if state_digest(prefix_for_suffix(model.encoder, stage2_blocks)) != prefix_hash:
            raise ValueError('Frozen prefix changed during training')
        del optimizer, ema, model
        model, transform, selected = load_checkpoint(output / 'best.pt', torch.device('cpu'))
        write_json(output / 'config.json', selected['config'])
        initial_state = torch.load(initial_path, map_location='cpu', weights_only=True)['state_dict']
        state_verification = assert_frozen_state(initial_state, selected['state_dict'], set(trainable))
        del initial_state, selected
        center, y_val = evaluate_cached(model, center_loader, torch.device('cpu'))
        flipped, flip_targets = evaluate_cached(model, flip_loader, torch.device('cpu'))
        if not np.array_equal(y_val, flip_targets):
            raise ValueError('Flipped validation targets differ')
    finally:
        train_dataset.close()
        center_dataset.close()
        flip_dataset.close()
    tta = (center.astype(np.float64) + flipped.astype(np.float64))/2
    if not np.array_equal(old_targets, y_val):
        raise ValueError('Existing ensemble targets differ')
    combined = weight*tta + (1-weight)*old
    results = {'center': save_validation(output, ids, y_val, center, classes)}
    for name, probabilities in [('tta', tta), ('ensemble', combined)]:
        folder = output / name
        folder.mkdir()
        results[name] = save_validation(folder, ids, y_val, probabilities, classes)
        write_json(folder / 'metrics.json', results[name])
    # Full-image reload checks the trained checkpoint and both fixed inference variants.
    full_ids, full_targets, full_views = neural_image_views(model, transform, validation,
        repo_path(config['data']['directory'])/'images', classes, 8)
    if full_ids != ids or not np.array_equal(full_targets, y_val):
        raise ValueError('Full-image validation rows differ')
    full_tta = (full_views[0].astype(np.float64)+full_views[1].astype(np.float64))/2
    if sha256(old_path) != old_hash or sha256(old_fresh_path) != old_fresh_hash:
        raise ValueError('Existing category ensemble predictions changed')
    full_combined = weight*full_tta + (1-weight)*old_fresh
    maximum_differences = {}
    fresh_hashes = {}
    for name, expected, actual in [('center', center, full_views[0]), ('tta', tta, full_tta),
                                    ('ensemble', combined, full_combined)]:
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
        if not np.array_equal(actual.argmax(1), expected.argmax(1)):
            raise ValueError(f'Full-image {name} labels differ')
        maximum_differences[name] = float(np.abs(actual-expected).max())
        fresh_folder = output/'full-image-recheck'/name
        fresh_folder.mkdir(parents=True)
        save_validation(fresh_folder, ids, y_val, actual, classes)
        fresh_hashes[name] = sha256(fresh_folder/'val_predictions.csv')
    reference = pd.read_csv(old_path, dtype={'id': str})
    combined_frame = pd.read_csv(output / 'ensemble/val_predictions.csv', dtype={'id': str})
    verification = {**state_verification, 'full_image_labels_match_all_variants': True,
                    'max_probability_differences': maximum_differences,
                    'fresh_predictions_sha256': fresh_hashes,
                    'initial_checkpoint_sha256': sha256(initial_path), 'checkpoint_sha256': sha256(output / 'best.pt'),
                    'existing_ensemble_predictions_sha256': old_hash,
                    'existing_fresh_ensemble_predictions_sha256': sha256(old_fresh_path)}
    if any(sha256(Path(path)) != digest for path, digest in inputs.items()):
        raise ValueError('Fine-tuning source/reference inputs changed during execution')
    write_json(output / 'verification.json', verification)
    reference_run_id = old_path.parent.parent.name+'-'+old_path.parent.name
    summary = {**results['center'], 'variants': results, 'best_epoch': best_epoch,
               'resumed_from_epoch': resume_from_epoch,
               'epoch_restart_state_sha256': sha256(output/'resume.pt') if (output/'resume.pt').exists() else None,
               'verification_only_partial_run': bool(recovery),
               'epochs_completed': epochs_completed, 'best_weight_source': best_source,
               'initial_correct': initial_metrics['correct'],
               'target_correct': goal_correct, 'any_variant_reaches_target': any(item['correct'] >= goal_correct for item in results.values()),
               'reference_ensemble_run': reference_run_id,
               'paired_ensemble_vs_reference': paired_comparison(reference, combined_frame), **verification}
    if old_path.parent.parent.name == 'E028-category-voting-v1':
        summary['paired_ensemble_vs_E028'] = summary['paired_ensemble_vs_reference']
    write_json(output / 'metrics.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--owner', required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    output, provenance = reserve_run(args.run_id)
    snapshot_sources(output)
    architecture = ('convnext_base_deeper_mixup' if config['training'].get('stage2_trainable_blocks', 0) else
                    'convnext_base_final_stage_mixup' if config['training'].get('mixup_alpha', 0) else
                    'convnext_base_augmented_final_stage')
    row = result_row(args.run_id, args.owner, provenance, architecture,
                     config['source']['checkpoint'], config['experiment']['decision_id'])
    row.update(hypothesis='Augmented cached views and regularization improve current-model generalization',
               reference_run=config['experiment']['reference_run'])
    started = time.perf_counter()
    rows = [row]
    try:
        metrics = run(config, output, provenance)
        row.update(status='completed', val_accuracy=metrics['val_accuracy'], val_examples=metrics['val_examples'])
        for name in ['tta', 'ensemble']:
            child = {**row, 'run_id': args.run_id + '-' + name, 'architecture': row['architecture'] + '-' + name,
                     'artifacts_path': row['artifacts_path'] + '/' + name,
                     'val_accuracy': metrics['variants'][name]['val_accuracy']}
            rows.append(child)
        print(metrics, flush=True)
    except Exception:
        (output / 'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        for item in rows:
            item['train_minutes'] = (time.perf_counter()-started)/60
            append_result(item)


if __name__ == '__main__':
    main()
