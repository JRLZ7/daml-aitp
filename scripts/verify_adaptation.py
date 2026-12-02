"""Recreate both adaptation candidates from weights and actual validation images."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import choose_device, repo_path, seed_everything, sha256, write_json
from src.dataset import SceneDataset, load_training_records
from src.evaluate import predict_probabilities, save_validation
from src.models import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite-dir', type=Path, required=True)
    parser.add_argument('--recheck-root', type=Path)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    args = parser.parse_args()
    suite = args.suite_dir
    config = json.loads((suite / 'config.json').read_text())
    summary = json.loads((suite / 'summary.json').read_text())
    histories = [pd.read_csv(suite / row['run_id'] / 'history.csv') for row in summary['runs']]
    for field in ('train_order_sha256', 'augmented_inputs_sha256'):
        if histories[0][field].tolist() != histories[1][field].tolist():
            raise ValueError(f'Training conditions differ: {field}')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    device = choose_device(args.device)
    torch.set_num_threads(4)
    seed_everything(config['training']['seed'])
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    output = args.recheck_root or suite / 'reload-check'
    output.mkdir(parents=True, exist_ok=False)
    source = repo_path(config['experiment']['source_checkpoint'])
    if sha256(source) != config['experiment']['source_checkpoint_sha256']:
        raise ValueError('Parent checkpoint checksum mismatch')
    parent = torch.load(source, map_location='cpu', weights_only=True)
    data = repo_path(config['data']['directory'])
    _, val, classes, metadata = load_training_records(data, repo_path(config['data']['split_directory']))
    verification = []
    for row in summary['runs']:
        run = suite / row['run_id']
        original = pd.read_csv(run / 'val_predictions.csv')
        records = val.iloc[:16].copy() if summary['diagnostic_smoke_only'] else val
        if (original.id.tolist() != records.id.tolist() or
                original.true_label.tolist() != records.label.tolist()):
            raise ValueError('Saved validation IDs/labels differ from the declared manifest')
        checkpoint_path = run / 'best.pt'
        if sha256(checkpoint_path) != row['checkpoint_sha256']:
            raise ValueError('Selected checkpoint checksum mismatch')
        model, transform, checkpoint = load_checkpoint(checkpoint_path, device)
        if (checkpoint['classes'] != classes or checkpoint['split_metadata'] != metadata or
                checkpoint['parent_checkpoint_sha256'] != sha256(source)):
            raise ValueError('Checkpoint class/split/parent lineage mismatch')
        trainable = set(json.loads((run / 'trainable_parameters.json').read_text()))
        frozen, changed = 0, []
        for name, value in model.state_dict().items():
            equal = torch.equal(value.detach().cpu(), parent['state_dict'][name])
            if name not in trainable:
                if not equal:
                    raise ValueError(f'Frozen state changed: {name}')
                frozen += 1
            elif not equal:
                changed.append(name)
        if not any(n.startswith('head.') for n in changed):
            raise ValueError('Classifier did not update')
        if row['scope'] != 'head-control' and not any(n.startswith('encoder.') for n in changed):
            raise ValueError('Adaptation did not update encoder')
        loader = DataLoader(SceneDataset(records, data / 'images', classes, transform),
                            batch_size=config['training']['batch_size'], shuffle=False, num_workers=0)
        ids, targets, probabilities = predict_probabilities(model, loader, device)
        if ids != original.id.tolist() or [classes[i] for i in probabilities.argmax(1)] != original.pred_label.tolist():
            raise ValueError('Saved-checkpoint predictions do not reproduce exactly')
        previous = original[['p_' + c for c in classes]].to_numpy()
        np.testing.assert_allclose(probabilities, previous, atol=1e-5, rtol=0)
        directory = output / row['run_id']
        directory.mkdir()
        save_validation(directory, ids, targets, probabilities, classes)
        verification.append({'run_id': row['run_id'], 'checkpoint_sha256': row['checkpoint_sha256'],
                             'all_labels_reproduced': True, 'validation_rows': len(ids),
                             'max_probability_difference': float(np.max(np.abs(probabilities - previous))),
                             'frozen_tensors_verified': frozen, 'changed_trainable_tensors': changed})
        del model, checkpoint
        if device.type == 'mps':
            torch.mps.empty_cache()
        elif device.type == 'cuda':
            torch.cuda.empty_cache()
    result = {'runs': verification, 'same_augmented_inputs_all_epochs': True,
              'diagnostic_smoke_only': summary['diagnostic_smoke_only'],
              'device': str(device), 'cuda_execution': device.type == 'cuda'}
    write_json(output / 'verification.json', result)
    print(json.dumps({**result, 'runs': [{k: v for k, v in r.items() if k != 'changed_trainable_tensors'} for r in verification]}, indent=2))


if __name__ == '__main__':
    main()
