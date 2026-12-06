import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.views import TenViews, probabilities_from_views, predict_views
from src.confirm_views import fixed_head


class PixelModel(nn.Module):
    def forward(self, images):
        values = images.flatten(1).mean(1)
        return torch.stack([values, -values], 1)


class ViewTests(unittest.TestCase):
    def test_fresh_fixed_epoch_head_is_reproducible_without_validation_inputs(self):
        torch.manual_seed(9)
        pool = torch.rand(3, 8, 4)
        targets = torch.tensor([0, 1, 0, 1, 1, 0, 1, 0])
        settings = {'seed': 42, 'learning_rate': .01, 'weight_decay': .0001, 'head_batch_size': 4}
        first, second = nn.Linear(4, 2), nn.Linear(4, 2)
        fixed_head(first, pool, targets, 3, True, settings)
        torch.manual_seed(987)
        fixed_head(second, pool, targets, 3, True, settings)
        for a, b in zip(first.parameters(), second.parameters()):
            self.assertTrue(torch.equal(a, b))

    def test_ten_views_preserve_corner_and_flip_order(self):
        image = Image.new('RGB', (400, 320), 'white')
        image.paste('red', (0, 0, 20, 20))
        image.paste('blue', (380, 300, 400, 320))
        values = TenViews([0, 0, 0], [1, 1, 1])(image)
        self.assertEqual(tuple(values.shape), (10, 3, 288, 288))
        self.assertTrue(torch.equal(values[0, :, 0, 0], torch.tensor([1., 0., 0.])))
        self.assertTrue(torch.equal(values[3, :, -1, -1], torch.tensor([0., 0., 1.])))
        for view in range(5):
            self.assertTrue(torch.equal(values[5 + view], values[view].flip(-1)))

    def test_averaging_is_over_probabilities_not_features(self):
        head = nn.Linear(1, 2)
        with torch.no_grad():
            head.weight.copy_(torch.tensor([[1.], [-1.]]))
            head.bias.copy_(torch.tensor([1., 0.]))
        features = torch.tensor([[[-2.], [2.]]])
        actual = probabilities_from_views(head, features)
        expected = head(features[0]).softmax(1).mean(0).detach().numpy()
        np.testing.assert_allclose(actual[0], expected, atol=1e-7)
        self.assertFalse(np.allclose(actual[0], head(features.mean(1)).softmax(1).detach().numpy()[0]))

    def test_chunked_view_prediction_keeps_image_ids_and_groups(self):
        model = PixelModel()
        values = torch.tensor([[[[[1.]]], [[[2.]]], [[[3.]]]],
                               [[[[-1.]]], [[[-2.]]], [[[-3.]]]]])
        records = [(values[0], 0, 'neutral_b'), (values[1], 1, 'neutral_a')]
        ids, targets, actual = predict_views(model, DataLoader(records, batch_size=2), torch.device('cpu'), 2)
        self.assertEqual(ids, ['neutral_b', 'neutral_a'])
        self.assertEqual(targets.tolist(), [0, 1])
        expected = model(values.reshape(6, 1, 1, 1)).softmax(1).reshape(2, 3, 2).double().mean(1).numpy()
        np.testing.assert_allclose(actual, expected)


if __name__ == '__main__':
    unittest.main()
