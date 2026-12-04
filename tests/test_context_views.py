import unittest

import torch
from torchvision import transforms as T

from src.context_views import LongAxisCrop, context_transform


class ContextViewTests(unittest.TestCase):
    def test_fixed_ends_keep_landscape_and_portrait_context(self):
        landscape = torch.arange(3*4*9).reshape(3, 4, 9)
        torch.testing.assert_close(LongAxisCrop(4, 'low')(landscape), landscape[:, :, :4])
        torch.testing.assert_close(LongAxisCrop(4, 'high')(landscape), landscape[:, :, -4:])
        portrait = landscape.transpose(1, 2)
        torch.testing.assert_close(LongAxisCrop(4, 'low')(portrait), portrait[:, :4, :])
        torch.testing.assert_close(LongAxisCrop(4, 'high')(portrait), portrait[:, -4:, :])
        square = torch.arange(3*6*6).reshape(3, 6, 6)
        torch.testing.assert_close(LongAxisCrop(4, 'low')(square), square[:, 1:5, :4])

    def test_replace_only_crop_without_mutating_published_transform(self):
        transform = T.Compose([T.Resize(4), T.CenterCrop(4), T.Normalize([0., 0., 0.], [1., 1., 1.])])
        alternate = context_transform(transform, 'high')
        self.assertIs(alternate.transforms[0], transform.transforms[0])
        self.assertIs(alternate.transforms[2], transform.transforms[2])
        self.assertIsInstance(transform.transforms[1], T.CenterCrop)
        self.assertIsInstance(alternate.transforms[1], LongAxisCrop)
        self.assertIs(context_transform(transform), transform)

    def test_invalid_view_size_and_unsupported_policy_rejected(self):
        for view in ['center', 'random']:
            with self.assertRaises(ValueError):
                LongAxisCrop(4, view)
        with self.assertRaises(ValueError):
            LongAxisCrop(0, 'low')
        with self.assertRaises(ValueError):
            LongAxisCrop(8, 'low')(torch.zeros(3, 4, 4))
        with self.assertRaises(ValueError):
            context_transform(T.Compose([T.Resize(8)]), 'low')
