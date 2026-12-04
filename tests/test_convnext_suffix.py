import unittest

import torch
from timm.models.convnext import ConvNeXt

from src.augmented_finetune import assert_frozen_state
from src.convnext_suffix import configure_suffix, prefix_for_suffix, suffix_logits
from src.timm_models import state_digest


class ConvnextSuffixTests(unittest.TestCase):
    def test_deeper_boundary_matches_full_forward_and_updates_only_allowed_blocks(self):
        class TinyScene(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = ConvNeXt(num_classes=0, depths=(1, 1, 3, 1), dims=(4, 8, 16, 32))
                self.head = torch.nn.Linear(32, 2)

            def forward(self, images):
                return self.head(self.encoder(images))

        torch.set_num_threads(1)
        model = TinyScene().eval()
        images = torch.randn(2, 3, 64, 64)
        with torch.inference_mode():
            expected = model(images)
            for count in [0, 1, 2, 3]:
                actual = suffix_logits(model, prefix_for_suffix(model.encoder, count)(images), count)
                torch.testing.assert_close(actual, expected)
        allowed = set(configure_suffix(model, 2))
        self.assertTrue(any(name.startswith('encoder.stages.2.blocks.1.') for name in allowed))
        self.assertFalse(any(name.startswith('encoder.stages.2.blocks.0.') for name in allowed))
        self.assertFalse(any(name.startswith('encoder.stages.2.downsample.') for name in allowed))
        prefix = prefix_for_suffix(model.encoder, 2)
        digest = state_digest(prefix)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        with torch.no_grad():
            activations = prefix(images).detach()
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.01)
        loss = torch.nn.functional.cross_entropy(suffix_logits(model, activations, 2), torch.tensor([0, 1]))
        loss.backward()
        optimizer.step()
        result = assert_frozen_state(before, model.state_dict(), allowed)
        self.assertGreater(result['changed_stage2_tensors'], 0)
        self.assertEqual(state_digest(prefix), digest)
        illegal = {name: value.clone() for name, value in model.state_dict().items()}
        illegal['encoder.stages.2.blocks.0.gamma'].add_(1)
        with self.assertRaisesRegex(ValueError, 'Frozen state changed'):
            assert_frozen_state(before, illegal, allowed)
        for invalid in [-1, 4, .5, True]:
            with self.assertRaises(ValueError):
                prefix_for_suffix(model.encoder, invalid)
