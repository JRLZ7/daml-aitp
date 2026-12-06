"""Verify frozen tensors and independently saved control-head probabilities."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .common import sha256, write_json


def verify_checkpoints(control_path, tuned_path, pooled_validation_path, control_predictions_path):
    control = torch.load(control_path, map_location='cpu', weights_only=True)
    tuned = torch.load(tuned_path, map_location='cpu', weights_only=True)
    for field in ('architecture', 'classes', 'pretrained_weights', 'pretrained_source',
                  'preprocessing', 'split_metadata'):
        if control[field] != tuned[field]:
            raise ValueError(f'Control and fine-tuned {field} differ')
    if control['architecture'] != 'convnext_base':
        raise ValueError('Verification supports the ConvNeXt final-stage recipe')
    before, after = control['state_dict'], tuned['state_dict']
    if before.keys() != after.keys():
        raise ValueError('Checkpoint state keys differ')
    changed = []
    frozen_count = 0
    for name in before:
        allowed = name.startswith(('encoder.stages.3.', 'head.'))
        equal = torch.equal(before[name], after[name])
        if not allowed:
            frozen_count += 1
            if not equal:
                raise ValueError(f'Unexpected change to frozen tensor: {name}')
        elif not equal:
            changed.append(name)
    if not any(name.startswith('encoder.stages.3.') for name in changed):
        raise ValueError('Final encoder stage did not change')
    if not any(name.startswith('head.') for name in changed):
        raise ValueError('Scene head did not change')
    features, targets, ids = torch.load(pooled_validation_path, map_location='cpu', weights_only=True)
    frame = pd.read_csv(control_predictions_path, dtype={'id': str})
    classes = control['classes']
    if (frame['id'].tolist() != ids or
            frame['true_label'].tolist() != [classes[i] for i in targets.tolist()]):
        raise ValueError('Control cache and prediction IDs/targets differ')
    with torch.inference_mode():
        probabilities = torch.nn.functional.linear(
            features, before['head.weight'], before['head.bias']).softmax(1).numpy()
    expected = frame[['p_' + label for label in classes]].to_numpy()
    np.testing.assert_allclose(probabilities, expected, rtol=0, atol=1e-7)
    if not np.array_equal(probabilities.argmax(1), expected.argmax(1)):
        raise ValueError('Reloaded control-head labels differ')
    return {'control_checkpoint_sha256': sha256(control_path),
            'tuned_checkpoint_sha256': sha256(tuned_path),
            'all_frozen_tensors_unchanged': True, 'frozen_tensor_count': frozen_count,
            'final_stage_changed': True, 'scene_head_changed': True,
            'changed_tensor_names': changed,
            'control_saved_head_probabilities_match': True,
            'control_max_probability_difference': float(np.abs(probabilities - expected).max()),
            'validation_examples': len(ids),
            'scope': 'Checkpoint-state and cached-control-head verification; full-image tuned reload is recorded by src.finetune'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control-dir', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    result = verify_checkpoints(args.control_dir / 'best.pt', args.run_dir / 'best.pt',
                                args.run_dir / 'validation_pooled.pt',
                                args.control_dir / 'val_predictions.csv')
    write_json(args.run_dir / 'checkpoint_verification.json', result)
    print(result)


if __name__ == '__main__':
    main()
