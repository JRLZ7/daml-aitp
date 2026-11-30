"""Verify an E013 frozen checkpoint against cached features and full-image reload."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import sha256, write_json
from src.models import load_checkpoint
from src.timm_models import state_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--recheck-dir', required=True, type=Path)
    args = parser.parse_args()
    run, recheck = args.run_dir, args.recheck_dir
    torch.set_num_threads(4)
    model, _, checkpoint = load_checkpoint(run / 'best.pt', torch.device('cpu'))
    metrics = json.loads((run / 'metrics.json').read_text())
    assert sha256(run / 'best.pt') == metrics['checkpoint_sha256']
    assert state_digest(model.encoder) == metrics['encoder_verification']['initial_sha256']
    cache = torch.load(run / 'features.pt', weights_only=True, map_location='cpu')
    assert cache['classes'] == checkpoint['classes']
    assert cache['split_metadata'] == checkpoint['split_metadata']
    assert cache['preprocessing'] == checkpoint['preprocessing']
    fitting, validation = cache['batches']['train'], cache['batches']['validation']
    assert not set(fitting[2]) & set(validation[2])
    with torch.inference_mode():
        expected = model.head(validation[0]).softmax(1).numpy()
    original = pd.read_csv(run / 'val_predictions.csv')
    reloaded = pd.read_csv(recheck / 'val_predictions.csv')
    assert original['id'].tolist() == validation[2] == reloaded['id'].tolist()
    assert original['true_label'].tolist() == reloaded['true_label'].tolist()
    assert original['pred_label'].tolist() == reloaded['pred_label'].tolist()
    columns = ['p_' + c for c in checkpoint['classes']]
    cached = original[columns].to_numpy()
    full = reloaded[columns].to_numpy()
    np.testing.assert_allclose(expected, cached, rtol=0, atol=1e-7)
    # GPU batch-size changes can introduce rounding differences. Labels must match.
    np.testing.assert_allclose(full, cached, rtol=0, atol=1e-5)
    verification = {'checkpoint_sha256': metrics['checkpoint_sha256'],
                    'encoder_unchanged': True, 'full_image_labels_match': True,
                    'class_order_and_split_match': True, 'validation_examples': len(original),
                    'max_probability_difference': float(np.abs(full - cached).max()),
                    'cached_head_max_difference': float(np.abs(expected - cached).max()),
                    'recheck_path': str(recheck)}
    write_json(run / 'verification.json', verification)
    print(json.dumps(verification, indent=2))


if __name__ == '__main__':
    main()
