"""Verify E003 validation predictions and compare them on the shared IDs."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from .common import repo_path, sha256, write_json
from .dataset import load_training_records


def compare(run, center, whole, historical, replay, output):
    _, val, classes, _ = load_training_records(repo_path('data/raw'), repo_path('splits'))
    paired = val.set_index('id')[['label']].rename(columns={'label': 'truth'})
    inputs = {'convnext': run / 'val_predictions.csv', 'center': center,
              'whole': whole, 'resnet18': historical, 'reload': replay}
    for name, path in inputs.items():
        frame = pd.read_csv(path, dtype=str).rename(columns={
            'image_id': 'id', 'predicted_label': 'pred_label', 'label': 'true_label'
        }).set_index('id')
        if not frame.index.is_unique or set(frame.index) != set(paired.index):
            raise ValueError(f'Validation membership mismatch for {name}')
        frame = frame.loc[paired.index]
        if not frame.true_label.eq(paired.truth).all() or not frame.pred_label.isin(classes).all():
            raise ValueError(f'Label mismatch for {name}')
        paired[name] = frame.pred_label
    if not paired.pop('reload').equals(paired.convnext):
        raise ValueError('Reload predictions differ')
    correct = paired.drop(columns='truth').eq(paired.truth, axis='index')
    shared = {}
    changes = {}
    for name in ['center', 'whole', 'resnet18']:
        changes[name] = {'fixes': int((correct.convnext & ~correct[name]).sum()),
                         'losses': int((~correct.convnext & correct[name]).sum())}
    for name in ['whole', 'resnet18']:
        missed = ~correct.center & ~correct[name]
        shared[name] = {'both_wrong': int(missed.sum()),
                        'recovered': int((missed & correct.convnext).sum())}

    checkpoint = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
    source = checkpoint['pretrained_source']
    official_path = Path(torch.hub.get_dir()) / 'checkpoints' / Path(source['url']).name
    if sha256(official_path) != source['sha256']:
        raise ValueError('Pretrained weight digest differs from run')
    official = torch.load(official_path, map_location='cpu', weights_only=True)
    retained = {k: v for k, v in official.items() if not k.startswith('classifier.2.')}
    trained = {k.removeprefix('encoder.'): v for k, v in checkpoint['state_dict'].items()
               if k.startswith('encoder.')}
    if retained.keys() != trained.keys() or any(
            not torch.equal(v, trained[k]) for k, v in retained.items()):
        raise ValueError('Frozen encoder differs from source')

    output.mkdir(parents=True, exist_ok=True)
    paired.to_csv(output / 'paired_predictions.csv')
    write_json(output / 'comparison.json', {
        'validation_examples': len(paired), 'correct': correct.sum().to_dict(),
        'paired_vs_convnext': changes, 'shared_errors_with_center': shared,
        'matched_reload_predictions': len(paired), 'verified_encoder_tensors': len(retained),
        'input_sha256': {name: sha256(path) for name, path in inputs.items()}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--center', type=Path, required=True)
    parser.add_argument('--whole', type=Path, required=True)
    parser.add_argument('--historical', type=Path, required=True)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    compare(**vars(args))
