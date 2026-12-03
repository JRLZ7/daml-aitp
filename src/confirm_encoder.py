"""Locked-epoch V2 confirmation on the already fixed seed1337 assignment."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch

from .common import ROOT, git_state, load_config, repo_path, sha256, write_json
from .confirm_views import fixed_head
from .dataset import load_training_records
from .evaluate import save_validation
from .models import load_checkpoint
from .regularization import check_cached_batch, paired_comparison
from .timm_models import state_digest
from .train import append_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--split-dir', type=Path, default=ROOT / 'outputs/E020-view-confirm-v1/split')
    parser.add_argument('--reference-dir', type=Path, default=ROOT / 'outputs/E020-view-confirm-v1/E020-view-confirm-v1-base')
    parser.add_argument('--run-id', default='E022-v2-confirm-v1')
    parser.add_argument('--owner', required=True)
    args = parser.parse_args()
    metrics = json.loads((args.source_run / 'metrics.json').read_text())
    note = ROOT / 'experiments/notes' / f'{args.run_id}.md'
    if not note.is_file() or args.run_id in pd.read_csv(ROOT / 'experiments/results.csv').run_id.tolist():
        raise ValueError('Missing note or existing run ID')
    output = ROOT / 'outputs' / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    if metrics['correct'] < 952:
        write_json(output / 'summary.json', {'performed': False, 'reason': 'Did not meet predeclared +5-image threshold'})
        print('V2 confirmation skipped: no qualifying original-split gain.')
        return
    torch.set_num_threads(4)
    provenance = git_state()
    write_json(output / 'git.json', provenance)
    (output / 'environment.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    source = args.source_run / 'best.pt'
    if sha256(source) != metrics['checkpoint_sha256']:
        raise ValueError('Source checkpoint checksum mismatch')
    model, _, parent = load_checkpoint(source, torch.device('cpu'))
    model.encoder.requires_grad_(False).eval()
    digest = state_digest(model.encoder)
    cache = torch.load(args.source_run / 'features.pt', map_location='cpu', weights_only=True)
    config = json.loads((args.source_run / 'config.json').read_text())
    data = repo_path(config['data']['directory'])
    old_fit, old_val, classes, original_metadata = load_training_records(data, repo_path(config['data']['split_directory']))
    if cache['classes'] != classes or cache['split_metadata'] != original_metadata:
        raise ValueError('V2 cache class order or original split mismatch')
    for name, records in [('train', old_fit), ('validation', old_val)]:
        check_cached_batch(cache['batches'][name], records, classes)
    fit, val, _, metadata = load_training_records(data, args.split_dir)
    if metadata['seed'] != 1337:
        raise ValueError('Confirmation must use the predeclared seed1337 assignment')
    all_features = torch.cat([cache['batches']['train'][0], cache['batches']['validation'][0]])
    all_targets = torch.cat([cache['batches']['train'][1], cache['batches']['validation'][1]])
    ids = cache['batches']['train'][2] + cache['batches']['validation'][2]
    lookup = {identifier: index for index, identifier in enumerate(ids)}
    fitting = torch.tensor([lookup[i] for i in fit.id])
    validation = torch.tensor([lookup[i] for i in val.id])
    x_fit, y_fit = all_features[fitting], all_targets[fitting]
    x_val, y_val = all_features[validation], all_targets[validation]
    mapping = {c: i for i, c in enumerate(classes)}
    if not np.array_equal(y_fit.numpy(), fit.label.map(mapping)) or not np.array_equal(y_val.numpy(), val.label.map(mapping)):
        raise ValueError('Reindexed V2 target mismatch')
    epochs = metrics['best_epoch']
    write_json(output / 'config.json', {'source_run': str(args.source_run), 'source_checkpoint_sha256': sha256(source),
               'features_sha256': sha256(args.source_run / 'features.pt'), 'epochs_locked_from_original_split': epochs,
               'split_dir': str(args.split_dir), 'reference_dir': str(args.reference_dir),
               'seed': 1337, 'head_seed': 42, 'new_epoch_selection': False})
    fixed_head(model.head, x_fit.unsqueeze(0), y_fit, epochs, False, config['training'] | {'seed': 42})
    with torch.inference_mode():
        probabilities = model.head(x_val).softmax(1).numpy()
    result = save_validation(output, val.id.tolist(), y_val.numpy(), probabilities, classes)
    reference = pd.read_csv(args.reference_dir / 'val_predictions.csv')
    candidate = pd.read_csv(output / 'val_predictions.csv')
    comparison = paired_comparison(reference, candidate)
    checkpoint = {k: v for k, v in parent.items() if k != 'state_dict'}
    checkpoint.update(state_dict=model.state_dict(), split_metadata=metadata, confirmation_only=True,
                      best_epoch=epochs, provenance=provenance)
    torch.save(checkpoint, output / 'best.pt')
    if state_digest(model.encoder) != digest:
        raise ValueError('Frozen V2 encoder changed')
    result.update(epochs_locked=epochs, checkpoint_sha256=sha256(output / 'best.pt'),
                  paired_vs_fresh_baseline=comparison, encoder_unchanged=True,
                  new_epoch_selection=False, reused_confirmation_assignment=True,
                  not_an_independent_final_test=True)
    write_json(output / 'metrics.json', result)
    append_result({'run_id': args.run_id, 'date': datetime.now(ZoneInfo('America/New_York')).date().isoformat(),
                   'owner': args.owner, 'decision_id': 'D-E022', 'hypothesis': 'ImageNet V2 recipe improves with fresh locked-epoch heads',
                   'reference_run': args.reference_dir.name, 'status': 'completed', 'code_commit': provenance['commit'],
                   'dirty_worktree': provenance['dirty'], 'config_path': str((output / 'config.json').relative_to(ROOT)),
                   'split_metadata_path': str((args.split_dir / 'metadata.json').relative_to(ROOT)), 'seed': 1337,
                   'architecture': 'convnextv2_base', 'pretrained_source': parent['pretrained_weights'],
                   'val_accuracy': result['val_accuracy'], 'val_examples': len(val), 'train_minutes': '',
                   'artifacts_path': str(output.relative_to(ROOT)), 'notes_path': str(note.relative_to(ROOT))})
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
