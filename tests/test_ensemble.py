import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torchvision.transforms import ToTensor

from src.common import sha256
from src.ensemble import align_probabilities, average_probabilities, main


class ConstantModel(nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.register_buffer('logits', torch.tensor(logits, dtype=torch.float32))

    def forward(self, images):
        return self.logits.expand(len(images), -1)


class EnsembleTests(unittest.TestCase):
    def test_alignment_uses_ids_and_named_class_columns(self):
        records = pd.DataFrame({'id': ['b', 'a'], 'label': ['room2', 'room1']})
        frame = pd.DataFrame({'id': ['a', 'b'], 'true_label': ['room1', 'room2'],
                              'p_room2': [.1, .8], 'p_room1': [.9, .2],
                              'pred_label': ['room1', 'room2']})
        expected = np.array([[.8, .2], [.1, .9]])
        np.testing.assert_allclose(align_probabilities(frame, records, ['room2', 'room1']), expected)
        for field, values in [('id', ['a', 'a']), ('true_label', ['room2', 'room1'])]:
            bad = frame.copy()
            bad[field] = values
            with self.assertRaises(ValueError):
                align_probabilities(bad, records, ['room2', 'room1'])
        with self.assertRaises(ValueError):
            align_probabilities(frame.drop(columns='p_room1'), records, ['room2', 'room1'])

    def test_invalid_probabilities_and_weights_are_rejected(self):
        good = np.array([[.2, .8], [.9, .1]])
        np.testing.assert_allclose(average_probabilities([good, good[:, ::-1]], [.5, .5]), .5)
        for weights in ([.5, .6], [-.1, 1.1], [float('nan'), .5]):
            with self.assertRaises(ValueError):
                average_probabilities([good, good], weights)
        for bad in (np.array([[.3, .8], [.9, .1]]), np.array([[np.nan, .8], [.9, .1]]), good[:1]):
            with self.assertRaises(ValueError):
                average_probabilities([good, bad], [.5, .5])

    def test_image_inference_preserves_sample_order_and_ignores_test_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'images').mkdir()
            for name in ('a', 'b'):
                Image.new('RGB', (8, 8), 'gray').save(root / 'images' / f'{name}.jpg')
            classes = ['room2', 'room1']
            pd.DataFrame({'label': classes}).to_csv(root / 'classes.csv', index=False)
            pd.DataFrame({'id': ['a', 'b'], 'file_path': ['a.jpg', 'b.jpg'],
                          'label': ['INVALID', 'INVALID']}).to_csv(root / 'test.csv', index=False)
            pd.DataFrame({'id': ['b', 'a'], 'label': ['room1', 'room1']}).to_csv(root / 'sample_submission.csv', index=False)
            members = []
            for name in ('one', 'two'):
                checkpoint = root / f'{name}.pt'
                checkpoint.write_bytes(name.encode())
                members.append({'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
                                'weight': .5, 'batch_size': 1})
            recipe = {'classes': classes, 'split_metadata': {'split': 42}, 'seed': 42,
                      'combination': 'arithmetic_mean_of_softmax_probabilities', 'members': members}
            path = root / 'recipe.json'
            path.write_text(json.dumps(recipe))
            loaded = [(ConstantModel([0, 2]), ToTensor(), recipe),
                      (ConstantModel([0, 1]), ToTensor(), recipe)]
            argv = ['ensemble', 'predict', '--recipe', str(path), '--data-dir', str(root),
                    '--device', 'cpu', '--output', str(root / 'predictions.csv')]
            with patch('sys.argv', argv), patch('src.ensemble.load_checkpoint', side_effect=loaded):
                main()
            self.assertEqual(pd.read_csv(root / 'predictions.csv').to_dict('list'),
                             {'id': ['b', 'a'], 'label': ['room1', 'room1']})


if __name__ == '__main__':
    unittest.main()
