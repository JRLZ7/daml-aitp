"""Predeclared fresh-head confirmation; no epoch selection on the new split."""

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
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .adapt import AugmentedRecords, train_transform
from .common import ROOT, choose_device, git_state, repo_path, seed_everything, sha256, write_json
from .dataset import SceneDataset, load_training_records
from .evaluate import save_validation
from .models import load_checkpoint
from .regularization import paired_comparison
from .timm_models import state_digest
from .train import append_result, extract_features
from .views import extract_view_features, make_views, probabilities_from_views


def fixed_head(head, pool, targets, epochs, augmented, training):
    torch.manual_seed(training['seed'])
    head.reset_parameters()
    optimizer = torch.optim.AdamW(head.parameters(), lr=training['learning_rate'], weight_decay=training['weight_decay'])
    generator = torch.Generator().manual_seed(training['seed'])
    criterion = nn.CrossEntropyLoss()
    for epoch in range(1, epochs + 1):
        if augmented:
            selection = torch.randint(len(pool), (len(targets),),
                                      generator=torch.Generator().manual_seed(10000 + training['seed'] + epoch))
            values = pool[selection, torch.arange(len(targets))]
        else:
            values = pool[0]
        loader = DataLoader(TensorDataset(values, targets), batch_size=training['head_batch_size'],
                            shuffle=True, generator=generator)
        for features, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            criterion(head(features), labels).backward()
            optimizer.step()
    head.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite-dir', type=Path, required=True)
    parser.add_argument('--run-prefix', default='E020-view-confirm-v1')
    parser.add_argument('--owner', required=True)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    args = parser.parse_args()
    source_suite = args.suite_dir
    config = json.loads((source_suite / 'config.json').read_text())
    summary = json.loads((source_suite / 'summary.json').read_text())
    conditions = summary['runs']
    choices = ('augmented', 'tta_original', 'tta_augmented')
    winner = max(choices, key=lambda k: (conditions[k]['correct'],
                 -conditions[k]['views_at_inference'], not conditions[k]['augmented']))
    selected = conditions[winner]
    output = ROOT / 'outputs' / args.run_prefix
    if output.exists():
        raise ValueError('Confirmation output exists; do not overwrite it')
    note = ROOT / 'experiments/notes' / f'{args.run_prefix}.md'
    if not note.is_file():
        raise ValueError('Missing predeclared confirmation note')
    run_ids = [f'{args.run_prefix}-base', f'{args.run_prefix}-candidate']
    if set(run_ids) & set(pd.read_csv(ROOT / 'experiments/results.csv').run_id):
        raise ValueError('Confirmation run ID already registered')
    output.mkdir(parents=True)
    write_json(output / 'selection.json', {'winner': winner, 'original_correct': selected['correct'],
               'reference_correct': conditions['control']['correct'], 'split_seed': 1337,
               'epoch_selection_on_confirmation': False})
    if selected['correct'] < conditions['control']['correct'] + 5:
        write_json(output / 'summary.json', {'performed': False,
                   'reason': 'No candidate met the predeclared +5-image threshold', 'winner': winner})
        print('No qualifying candidate; no new split or confirmation scores were generated.')
        return
    provenance = git_state()
    write_json(output / 'git.json', provenance)
    (output / 'environment.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    seed_everything(42)
    torch.set_num_threads(4)
    device = choose_device(args.device)
    data = repo_path(config['data']['directory'])
    old_fit, old_val, classes, old_metadata = load_training_records(data, repo_path(config['data']['split_directory']))
    source = repo_path(config['experiment']['checkpoint'])
    if sha256(source) != config['experiment']['checkpoint_sha256']:
        raise ValueError('Source checkpoint checksum mismatch')
    model, _, parent = load_checkpoint(source, torch.device('cpu'))
    model.encoder.requires_grad_(False).eval()
    encoder_digest = state_digest(model.encoder)
    if encoder_digest != summary['encoder_digest']:
        raise ValueError('Encoder differs from the original comparison')
    original_cache = torch.load(repo_path(config['experiment']['features']), map_location='cpu', weights_only=True)
    original_features = torch.cat([original_cache['batches']['train'][0], original_cache['batches']['validation'][0]])
    original_targets = torch.cat([original_cache['batches']['train'][1], original_cache['batches']['validation'][1]])
    original_ids = original_cache['batches']['train'][2] + original_cache['batches']['validation'][2]
    lookup = {identifier: i for i, identifier in enumerate(original_ids)}
    records = pd.read_csv(data / 'train.csv', dtype=str).sort_values('id').reset_index(drop=True)
    fit, val = train_test_split(records, test_size=.2, stratify=records.label, random_state=1337)
    fit, val = fit.sort_values('id').reset_index(drop=True), val.sort_values('id').reset_index(drop=True)
    split = output / 'split'
    split.mkdir()
    fit[['id']].to_csv(split / 'train_ids.csv', index=False)
    val[['id']].to_csv(split / 'val_ids.csv', index=False)
    metadata = {'manifest_sha256': old_metadata['manifest_sha256'],
                'split_sha256': {f: sha256(split / f) for f in ('train_ids.csv', 'val_ids.csv')},
                'train_rows': len(fit), 'validation_rows': len(val), 'seed': 1337,
                'split_method': 'Predeclared stratified seed1337; sort subset IDs',
                'not_an_independent_final_test': True}
    write_json(split / 'metadata.json', metadata)
    # Validate the new split with the same shared loader before fitting anything.
    checked_fit, checked_val, checked_classes, _ = load_training_records(data, split)
    if checked_fit.id.tolist() != fit.id.tolist() or checked_val.id.tolist() != val.id.tolist() or checked_classes != classes:
        raise ValueError('Confirmation split roundtrip differs')
    fit_index = torch.tensor([lookup[i] for i in fit.id])
    val_index = torch.tensor([lookup[i] for i in val.id])
    y_fit = original_targets[fit_index]
    y_val = original_targets[val_index]
    mapping = {c: i for i, c in enumerate(classes)}
    if not np.array_equal(y_fit.numpy(), fit.label.map(mapping)) or not np.array_equal(y_val.numpy(), val.label.map(mapping)):
        raise ValueError('Reindexed feature labels differ from new split')
    pool = original_features[fit_index].unsqueeze(0)
    needs_augmented = selected['augmented']
    if needs_augmented:
        augmented = torch.load(source_suite / 'augmented_features.pt', map_location='cpu', weights_only=True)
        if (augmented['ids'] != old_fit.id.tolist() or augmented['source_encoder_digest'] != encoder_digest or
                augmented['classes'] != classes):
            raise ValueError('Augmented feature lineage mismatch')
        pool = pool.repeat(3, 1, 1)
        old_lookup = {identifier: i for i, identifier in enumerate(augmented['ids'])}
        available = [i for i, identifier in enumerate(fit.id) if identifier in old_lookup]
        pool[:, available] = augmented['features'][:, [old_lookup[fit.id.iloc[i]] for i in available]]
        missing = [i for i, identifier in enumerate(fit.id) if identifier not in old_lookup]
        model.encoder.to(device)
        transform = train_transform(config['augmentation'], parent['preprocessing'])
        for view in (1, 2):
            dataset = AugmentedRecords(fit.iloc[missing], data / 'images', classes, transform, 42, view)
            loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)
            features, targets, ids = extract_features(model.encoder, loader, device, f'Confirmation augmented view {view}')
            if ids != fit.iloc[missing].id.tolist() or not torch.equal(targets, y_fit[missing]):
                raise ValueError('New fitting feature IDs/targets mismatch')
            pool[view, missing] = features
        model.encoder.cpu()
    validation_features = original_features[val_index]
    if selected['views_at_inference'] == 10:
        cached = torch.load(source_suite / 'validation_view_features.pt', map_location='cpu', weights_only=True)
        if (cached['ids'] != old_val.id.tolist() or cached['source_encoder_digest'] != encoder_digest or
                cached['classes'] != classes):
            raise ValueError('View feature lineage mismatch')
        old_lookup = {identifier: i for i, identifier in enumerate(cached['ids'])}
        combined = torch.empty(len(val), 10, original_features.shape[1])
        available = [i for i, identifier in enumerate(val.id) if identifier in old_lookup]
        combined[available] = cached['features'][[old_lookup[val.id.iloc[i]] for i in available]]
        missing = [i for i, identifier in enumerate(val.id) if identifier not in old_lookup]
        transform, _ = make_views(parent['preprocessing'])
        loader = DataLoader(SceneDataset(val.iloc[missing], data / 'images', classes, transform),
                            batch_size=8, shuffle=False, num_workers=0)
        model.encoder.to(device)
        features, targets, ids = extract_view_features(model.encoder, loader, device, 16)
        model.encoder.cpu()
        if ids != val.iloc[missing].id.tolist() or not torch.equal(targets, y_val[missing]):
            raise ValueError('Confirmation view IDs/targets mismatch')
        combined[missing] = features
        validation_views = combined
    else:
        validation_views = validation_features.unsqueeze(1)
    config_snapshot = {'original_suite': str(source_suite), 'original_winner': winner, 'seed': 1337,
                       'base_epochs': 9, 'candidate_epochs': conditions['augmented']['best_epoch'] if needs_augmented else 9,
                       'new_epoch_selection': False, 'source_config': config}
    write_json(output / 'config.json', config_snapshot)
    torch.save({'pool': pool, 'validation_original': validation_features, 'validation_views': validation_views,
                'fit_targets': y_fit, 'val_targets': y_val, 'fit_ids': fit.id.tolist(), 'val_ids': val.id.tolist(),
                'classes': classes, 'encoder_digest': encoder_digest}, output / 'features.pt')
    results = []
    for role, run_id in zip(('base', 'candidate'), run_ids):
        started = time.perf_counter()
        directory = output / run_id
        directory.mkdir()
        epochs = config_snapshot[f'{role}_epochs']
        augmented = role == 'candidate' and needs_augmented
        fixed_head(model.head, pool, y_fit, epochs, augmented, config['training'])
        with torch.inference_mode():
            probabilities = (probabilities_from_views(model.head, validation_views) if role == 'candidate'
                             else model.head(validation_features).softmax(1).numpy())
        result = save_validation(directory, val.id.tolist(), y_val.numpy(), probabilities, classes)
        result.update(epochs=epochs, new_epoch_selection=False, original_winner=winner,
                      val_loss=float(-np.log(np.maximum(probabilities[np.arange(len(y_val)), y_val.numpy()], 1e-15)).mean()))
        checkpoint = {k: v for k, v in parent.items() if k != 'state_dict'}
        checkpoint.update(state_dict=model.state_dict(), split_metadata=metadata, config=config_snapshot,
                          best_epoch=epochs, provenance=provenance, confirmation_only=True)
        torch.save(checkpoint, directory / 'best.pt')
        result['checkpoint_sha256'] = sha256(directory / 'best.pt')
        if role == 'candidate' and selected['views_at_inference'] == 10:
            _, policy = make_views(parent['preprocessing'])
            write_json(directory / 'recipe.json', {'checkpoint': str((directory / 'best.pt').relative_to(ROOT)),
                       'checkpoint_sha256': result['checkpoint_sha256'], 'classes': classes,
                       'split_metadata': metadata, 'views': policy, 'image_batch_size': 8, 'feature_batch_size': 16})
        if state_digest(model.encoder) != encoder_digest:
            raise ValueError('Frozen confirmation encoder changed')
        write_json(directory / 'metrics.json', result)
        append_result({'run_id': run_id, 'date': datetime.now(ZoneInfo('America/New_York')).date().isoformat(),
                       'owner': args.owner, 'decision_id': 'D-E020', 'hypothesis': 'A selected view recipe improves with freshly fitted heads on seed1337',
                       'reference_run': 'E013-convnext-frozen-v1' if role == 'base' else run_ids[0], 'status': 'completed',
                       'code_commit': provenance['commit'], 'dirty_worktree': provenance['dirty'],
                       'config_path': str((output / 'config.json').relative_to(ROOT)),
                       'split_metadata_path': str((split / 'metadata.json').relative_to(ROOT)), 'seed': 1337,
                       'architecture': 'convnext_base', 'pretrained_source': parent['pretrained_weights'],
                       'val_accuracy': result['val_accuracy'], 'val_examples': len(val),
                       'train_minutes': (time.perf_counter() - started) / 60,
                       'artifacts_path': str(directory.relative_to(ROOT)), 'notes_path': str(note.relative_to(ROOT))})
        results.append(result)
    comparison = paired_comparison(pd.read_csv(output / run_ids[0] / 'val_predictions.csv'),
                                   pd.read_csv(output / run_ids[1] / 'val_predictions.csv'))
    write_json(output / 'summary.json', {'performed': True, 'runs': results, 'paired': comparison,
               'fresh_heads': True, 'split_seed': 1337, 'epoch_counts_locked_before_confirmation': True,
               'not_an_independent_final_test': True})
    print(json.dumps({'original_winner': winner, 'runs': results, 'paired': comparison}, indent=2))


if __name__ == '__main__':
    main()
