"""Bounded frozen-head augmentation and ten-view factorial comparison."""

import argparse
import copy
from datetime import datetime
import json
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
from torch.utils.data import DataLoader, TensorDataset

from .adapt import AugmentedRecords, train_transform
from .common import ROOT, choose_device, git_state, load_config, repo_path, seed_everything, sha256, write_json
from .dataset import SceneDataset, load_training_records
from .evaluate import save_validation
from .models import load_checkpoint
from .regularization import check_cached_batch, paired_comparison
from .timm_models import state_digest
from .train import append_result, extract_features
from .views import extract_view_features, make_views, probabilities_from_views


def fit_head(head, pool, targets, validation, validation_targets, training, augmented):
    torch.manual_seed(training['seed'])
    head.reset_parameters()
    head.requires_grad_(True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=training['learning_rate'],
                                 weight_decay=training['weight_decay'])
    criterion = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(training['seed'])
    history, best, best_epoch, best_state = [], -1., None, None
    for epoch in range(1, training['epochs'] + 1):
        if augmented:
            selection = torch.randint(len(pool), (len(targets),),
                                      generator=torch.Generator().manual_seed(10000 + training['seed'] + epoch))
            features = pool[selection, torch.arange(len(targets))]
        else:
            features = pool[0]
        loader = DataLoader(TensorDataset(features, targets), batch_size=training['head_batch_size'],
                            shuffle=True, generator=generator)
        head.train()
        for values, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(values), labels)
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.no_grad():
            logits = head(validation)
            accuracy = float((logits.argmax(1) == validation_targets).float().mean())
            record = {'epoch': epoch, 'val_accuracy': accuracy,
                      'val_loss': float(criterion(logits, validation_targets)),
                      'train_original_accuracy': float((head(pool[0]).argmax(1) == targets).float().mean())}
        history.append(record)
        if accuracy > best:
            best, best_epoch, best_state = accuracy, epoch, copy.deepcopy(head.state_dict())
    head.load_state_dict(best_state)
    return best_epoch, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/view_experiments.yaml')
    parser.add_argument('--owner', required=True)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    args = parser.parse_args()
    config = load_config(args.config)
    experiment, training = config['experiment'], config['training']
    names = experiment['runs']
    suite_id = experiment['suite_id']
    if not all(re.fullmatch(r'[A-Za-z0-9_-]+', name) for name in [suite_id, *names.values()]):
        parser.error('Invalid suite/run ID')
    existing = pd.read_csv(ROOT / 'experiments/results.csv')['run_id'].tolist()
    if set(names.values()) & set(existing):
        parser.error('Run ID already recorded')
    for name in names.values():
        if not (ROOT / 'experiments/notes' / f'{name}.md').is_file():
            parser.error(f'Missing pre-run note: {name}')
    source_path = repo_path(experiment['checkpoint'])
    cache_path = repo_path(experiment['features'])
    if (sha256(source_path) != experiment['checkpoint_sha256'] or
            sha256(cache_path) != experiment['features_sha256']):
        parser.error('Pinned source/cache checksum differs')
    device = choose_device(args.device)
    seed_everything(training['seed'])
    torch.set_num_threads(4)
    provenance = git_state()
    output = ROOT / 'outputs' / suite_id
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'config.json', config)
    write_json(output / 'git.json', provenance)
    (output / 'environment.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    write_json(output / 'environment.json', {'python': sys.version, 'torch': str(torch.__version__),
               'device': str(device), 'command': sys.argv})
    data = repo_path(config['data']['directory'])
    fit, val, classes, metadata = load_training_records(data, repo_path(config['data']['split_directory']))
    model, _, parent = load_checkpoint(source_path, torch.device('cpu'))
    cache = torch.load(cache_path, map_location='cpu', weights_only=True)
    if (parent['architecture'] != 'convnext_base' or parent['classes'] != classes or cache['classes'] != classes or
            cache['split_metadata'] != metadata or parent['split_metadata'] != metadata or
            cache['preprocessing'] != parent['preprocessing']):
        raise ValueError('Source/cache architecture, class order, policy or split mismatch')
    for key, records in [('train', fit), ('validation', val)]:
        check_cached_batch(cache['batches'][key], records, classes)
    x_fit, y_fit, _ = cache['batches']['train']
    x_val, y_val, val_ids = cache['batches']['validation']
    reference = pd.read_csv(repo_path(experiment['reference_predictions']))
    if reference.id.tolist() != val_ids or reference.true_label.tolist() != val.label.tolist():
        raise ValueError('Reference validation IDs/labels differ')
    model.encoder.requires_grad_(False).eval()
    encoder_digest = state_digest(model.encoder)
    checkpoints, metrics, registered = {}, {}, set()
    current = 'control'
    start = time.perf_counter()

    def finish(key, directory, result):
        elapsed = (time.perf_counter() - start) / 60
        result.update(run_id=names[key], evaluation_or_training_minutes=elapsed,
                      encoder_unchanged=state_digest(model.encoder) == encoder_digest)
        if not result['encoder_unchanged']:
            raise ValueError('Frozen encoder changed')
        candidate = pd.read_csv(directory / 'val_predictions.csv')
        result['paired_vs_E013'] = paired_comparison(reference, candidate)
        write_json(directory / 'metrics.json', result)
        append_result({'run_id': names[key], 'date': datetime.now(ZoneInfo('America/New_York')).date().isoformat(),
                      'owner': args.owner, 'decision_id': 'D-E017-E019',
                      'hypothesis': experiment['hypothesis'], 'reference_run': 'E013-convnext-frozen-v1',
                      'status': 'completed', 'code_commit': provenance['commit'], 'dirty_worktree': provenance['dirty'],
                      'config_path': str((output / 'config.json').relative_to(ROOT)),
                      'split_metadata_path': 'splits/metadata.json', 'seed': training['seed'],
                      'architecture': 'convnext_base', 'pretrained_source': parent['pretrained_weights'],
                      'val_accuracy': result['val_accuracy'], 'val_examples': result['val_examples'],
                      'train_minutes': elapsed, 'artifacts_path': str(directory.relative_to(ROOT)),
                      'notes_path': f'experiments/notes/{names[key]}.md'})
        registered.add(key)
        metrics[key] = result
        print(f'{key}: {result["correct"]}/{result["val_examples"]} ({result["val_accuracy"]:.4%})', flush=True)

    def save_head(key, pool, augmented):
        nonlocal current
        current = key
        directory = output / names[key]
        directory.mkdir()
        best_epoch, history = fit_head(model.head, pool, y_fit, x_val, y_val, training, augmented)
        with torch.inference_mode():
            probabilities = model.head(x_val).softmax(1).numpy()
        result = save_validation(directory, val_ids, y_val.numpy(), probabilities, classes)
        pd.DataFrame(history).to_csv(directory / 'history.csv', index=False)
        checkpoint = {k: v for k, v in parent.items() if k != 'state_dict'}
        checkpoint.update(state_dict=model.state_dict(), config=config, best_epoch=best_epoch,
                          provenance=provenance, training_scope='frozen_augmented_head' if augmented else 'frozen_control',
                          parent_checkpoint_sha256=experiment['checkpoint_sha256'])
        path = directory / 'best.pt'
        torch.save(checkpoint, path)
        checkpoints[key] = path
        result.update(best_epoch=best_epoch, val_loss=history[best_epoch - 1]['val_loss'],
                      train_original_accuracy=history[best_epoch - 1]['train_original_accuracy'],
                      checkpoint_sha256=sha256(path), augmented=augmented, views_at_inference=1)
        if not augmented:
            if any(not torch.equal(model.state_dict()[n], value) for n, value in parent['state_dict'].items()):
                raise ValueError('Center control did not reproduce all parent tensors')
            if candidate_labels(probabilities) != reference.pred_label.tolist():
                raise ValueError('Center control did not reproduce all parent predictions')
            result['all_parent_tensors_reproduced'] = True
        finish(key, directory, result)

    def candidate_labels(probabilities):
        return [classes[i] for i in probabilities.argmax(1)]

    try:
        save_head('control', x_fit.unsqueeze(0), False)
        current, start = 'augmented', time.perf_counter()
        model.encoder.to(device)
        pools = [x_fit]
        transform = train_transform(config['augmentation'], parent['preprocessing'])
        augmentation_start = time.perf_counter()
        for view in (1, 2):
            dataset = AugmentedRecords(fit, data / 'images', classes, transform, training['seed'], view)
            loader = DataLoader(dataset, batch_size=config['data']['feature_batch_size'], shuffle=False, num_workers=0)
            values, targets, ids = extract_features(model.encoder, loader, device, f'Augmented fitting view {view}/2')
            if ids != fit.id.tolist() or not torch.equal(targets, y_fit):
                raise ValueError('Augmented feature IDs/targets differ')
            pools.append(values)
        model.encoder.cpu()
        pool = torch.stack(pools)
        torch.save({'features': pool, 'targets': y_fit, 'ids': fit.id.tolist(), 'classes': classes,
                    'split_metadata': metadata, 'source_encoder_digest': encoder_digest,
                    'augmentation': config['augmentation']}, output / 'augmented_features.pt')
        write_json(output / 'augmentation_runtime.json', {'seconds': time.perf_counter() - augmentation_start})
        save_head('augmented', pool, True)
        current, start = 'tta_original', time.perf_counter()
        transform, policy = make_views(parent['preprocessing'])
        loader = DataLoader(SceneDataset(val, data / 'images', classes, transform),
                            batch_size=config['data']['image_batch_size'], shuffle=False, num_workers=0)
        model.encoder.to(device)
        features, targets, ids = extract_view_features(model.encoder, loader, device, config['data']['feature_batch_size'])
        model.encoder.cpu()
        if ids != val_ids or not torch.equal(targets, y_val):
            raise ValueError('Fixed-view IDs/targets differ')
        torch.save({'features': features, 'targets': targets, 'ids': ids, 'classes': classes,
                    'split_metadata': metadata, 'policy': policy, 'source_encoder_digest': encoder_digest},
                   output / 'validation_view_features.pt')
        extraction_seconds = time.perf_counter() - start
        for key, checkpoint_path in [('tta_original', source_path), ('tta_augmented', checkpoints['augmented'])]:
            current = key
            directory = output / names[key]
            directory.mkdir()
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
            model.head.load_state_dict({n.removeprefix('head.'): v for n, v in checkpoint['state_dict'].items()
                                        if n.startswith('head.')})
            probabilities = probabilities_from_views(model.head, features)
            result = save_validation(directory, ids, targets.numpy(), probabilities, classes)
            recipe = {'checkpoint': str(checkpoint_path.relative_to(ROOT)), 'checkpoint_sha256': sha256(checkpoint_path),
                      'classes': classes, 'split_metadata': metadata, 'views': policy,
                      'image_batch_size': config['data']['image_batch_size'],
                      'feature_batch_size': config['data']['feature_batch_size']}
            write_json(directory / 'recipe.json', recipe)
            result.update(val_loss=float(-np.log(np.maximum(probabilities[np.arange(len(targets)), targets.numpy()], 1e-15)).mean()),
                          views_at_inference=10, augmented=key == 'tta_augmented',
                          shared_view_extraction_seconds=extraction_seconds)
            finish(key, directory, result)
    except Exception:
        (output / 'failure.txt').write_text(traceback.format_exc())
        if current not in registered:
            append_result({'run_id': names[current], 'date': datetime.now(ZoneInfo('America/New_York')).date().isoformat(),
                           'owner': args.owner, 'decision_id': 'D-E017-E019', 'status': 'failed',
                           'code_commit': provenance['commit'], 'dirty_worktree': provenance['dirty'],
                           'config_path': str((output / 'config.json').relative_to(ROOT)),
                           'architecture': 'convnext_base', 'artifacts_path': str(output.relative_to(ROOT)),
                           'notes_path': f'experiments/notes/{names[current]}.md'})
        raise
    write_json(output / 'summary.json', {'runs': metrics, 'encoder_digest': encoder_digest,
               'all_encoders_unchanged': True, 'test_inference_performed': False,
               'confirmation_split_performed': False})
    print(json.dumps({k: {f: v[f] for f in ('correct', 'val_examples', 'val_accuracy', 'val_loss')}
                      for k, v in metrics.items()}, indent=2))


if __name__ == '__main__':
    main()
