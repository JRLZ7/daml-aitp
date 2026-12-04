from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torchvision import transforms as T

from src.augmentation_cache import SeededSceneDataset, create_view, view_seed


class AugmentationCacheTests(unittest.TestCase):
    def test_reproducible_id_views_preserve_rng_and_roundtrip_prefix_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            generator = np.random.default_rng(42)
            for index in range(3):
                Image.fromarray(generator.integers(0, 255, (16, 18, 3), dtype=np.uint8)).save(root / f'{index}.png')
            records = pd.DataFrame({'id': ['a', 'b', 'c'], 'file_path': ['0.png', '1.png', '2.png'],
                                    'label': ['room'] * 3})
            transform = T.Compose([T.RandomResizedCrop((8, 8), scale=(.6, 1.)), T.ToTensor()])
            dataset = SeededSceneDataset(records, root, ['room'], transform, seed=42, view='aug0')
            state = torch.random.get_rng_state().clone()
            first = dataset[0][0]
            self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
            self.assertTrue(torch.equal(first, dataset[0][0]))
            reordered = SeededSceneDataset(records.iloc[::-1], root, ['room'], transform, seed=42, view='aug0')
            self.assertTrue(torch.equal(first, reordered[2][0]))
            alternate = SeededSceneDataset(records, root, ['room'], transform, seed=42, view='aug1')
            self.assertFalse(torch.equal(first, alternate[0][0]))
            prefix = nn.Conv2d(3, 2, 1).eval().requires_grad_(False)
            path = root / 'cache.npy'
            ids, targets = create_view(prefix, dataset, path, [2, 8, 8], batch_size=2)
            self.assertEqual(ids, ['a', 'b', 'c'])
            self.assertEqual(targets, [0, 0, 0])
            self.assertEqual(np.load(path).shape, (3, 2, 8, 8))
            self.assertNotEqual(view_seed(42, 'aug0', 'a'), view_seed(42, 'aug1', 'a'))


if __name__ == '__main__':
    unittest.main()
