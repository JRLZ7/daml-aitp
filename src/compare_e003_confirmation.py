"""Compare the fixed E003 confirmation checkpoint with the archived ResNet ensemble."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .common import repo_path, sha256, write_json
from .dataset import load_training_records
from .regularization import paired_comparison


def compare(run, reference, output):
    checkpoint_path = run / 'best.pt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    data = checkpoint['config']['data']
    _, validation, classes, metadata = load_training_records(
        repo_path(data['directory']), repo_path(data['split_directory']))
    if classes != checkpoint['classes'] or metadata != checkpoint['split_metadata']:
        raise ValueError('Checkpoint class order or split metadata mismatch')
    if checkpoint['best_epoch'] != 17 or checkpoint['config']['training']['selection_metric'] != 'fixed_final_epoch':
        raise ValueError('Expected the fixed 17-epoch checkpoint')

    truth = validation.set_index('id').label
    prediction_path = run / 'val_predictions.csv'
    replay_path = run / 'reload/val_predictions.csv'
    predictions = []
    for path in (reference, prediction_path, replay_path):
        frame = pd.read_csv(path, dtype={'id': str}).set_index('id')
        if not frame.index.is_unique or set(frame.index) != set(truth.index):
            raise ValueError(f'Validation IDs differ in {path}')
        frame = frame.loc[truth.index]
        if not frame.true_label.equals(truth) or not frame.pred_label.isin(classes).all():
            raise ValueError(f'Invalid ground truth or predicted labels in {path}')
        predictions.append(frame)
    ensemble, convnext, replay = predictions
    if not convnext.pred_label.equals(replay.pred_label):
        raise ValueError('Checkpoint replay predicted different labels')
    columns = [f'p_{label}' for label in classes]
    np.testing.assert_allclose(convnext[columns], replay[columns], atol=1e-5, rtol=1e-4)

    source = checkpoint['pretrained_source']
    official_path = Path(torch.hub.get_dir()) / 'checkpoints' / Path(source['url']).name
    if sha256(official_path) != source['sha256']:
        raise ValueError('Pretrained checkpoint digest mismatch')
    official = torch.load(official_path, map_location='cpu', weights_only=True)
    retained = {key: value for key, value in official.items() if not key.startswith('classifier.2.')}
    encoder = {key.removeprefix('encoder.'): value for key, value in checkpoint['state_dict'].items()
               if key.startswith('encoder.')}
    if encoder.keys() != retained.keys() or any(
            not torch.equal(encoder[key], value) for key, value in retained.items()):
        raise ValueError('Frozen encoder differs from the pretrained weights')

    ensemble_correct = int(ensemble.pred_label.eq(truth).sum())
    if ensemble_correct != 846 or len(truth) != 1066:
        raise ValueError('Expected the recorded E007/E008 ensemble result of 846/1,066')
    comparison = paired_comparison(ensemble.reset_index(), convnext.reset_index())
    convnext_correct = int(convnext.pred_label.eq(truth).sum())
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'true_label': truth, 'resnet_ensemble': ensemble.pred_label,
                  'convnext': convnext.pred_label}).to_csv(output / 'paired_predictions.csv')
    write_json(output / 'comparison.json', {
        'validation_examples': len(truth), 'ensemble_correct': ensemble_correct,
        'convnext_correct': convnext_correct, 'versus_ensemble': comparison,
        'replay_labels_matched': len(truth), 'frozen_encoder_tensors_verified': len(encoder),
        'checkpoint_sha256': sha256(checkpoint_path), 'reference_sha256': sha256(reference),
        'split_sha256': metadata['split_sha256'],
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    compare(args.run, args.reference, args.output)
