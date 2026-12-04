from pathlib import Path
import json
import tempfile
import time
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

from src.backbone_screen import BudgetExpired, BudgetLoader
from src.models import load_checkpoint
from src.timm_models import SOURCES, TimmSceneClassifier, input_policy, state_digest
from src.torchvision_backbones import IDENTIFIER, ShuffleSceneClassifier


class BackendTests(unittest.TestCase):
    def test_projected_prelogits_use_classifier_input_width(self):
        import gc
        root = Path(__file__).resolve().parents[1]
        catalog = json.loads((root / 'configs/backbone_sources.json').read_text())
        torch.set_num_threads(2)
        for slug, expected_width in [('mobilenet', 1280), ('vgg', 4096)]:
            with self.subTest(slug=slug):
                entry = next(item for item in catalog if item['slug'] == slug)
                model = TimmSceneClassifier(entry['identifier'], entry['model_config'], 2).eval()
                _, spec = input_policy(model)
                with torch.inference_mode():
                    features = model.encoder(torch.zeros(1, *spec['data_config']['input_size']))
                    self.assertEqual(tuple(features.shape), (1, expected_width))
                    self.assertEqual(tuple(model.head(features).shape), (1, 2))
                del model, features
                gc.collect()

    def test_timm_resnet_does_not_use_legacy_torchvision_loader(self):
        root = Path(__file__).resolve().parents[1]
        catalog = json.loads((root / 'configs/backbone_sources.json').read_text())
        entry = next(item for item in catalog if item['slug'] == 'resnet')
        identifier = entry['identifier']
        torch.set_num_threads(2)
        model = TimmSceneClassifier(identifier, entry['model_config'], 2)
        _, spec = input_policy(model)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            torch.save({'architecture': 'resnet50', 'backend': 'timm', 'classes': ['x', 'y'],
                        'pretrained_weights': identifier, 'preprocessing': spec,
                        'state_dict': model.state_dict(),
                        'pretrained_source': {'identifier': identifier, 'revision': SOURCES[identifier],
                                              'model_config': entry['model_config']}}, path)
            with patch('huggingface_hub.hf_hub_download', side_effect=AssertionError('network')):
                restored, _, _ = load_checkpoint(path, 'cpu')
            self.assertIsInstance(restored, TimmSceneClassifier)
            self.assertEqual(state_digest(restored), state_digest(model))

    def test_torchvision_shuffle_restores_explicit_weights_policy_offline(self):
        from torchvision.models import ShuffleNet_V2_X1_0_Weights
        from src.preprocessing import make_preprocessing
        weights = ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1
        model = ShuffleSceneClassifier(2).eval()
        _, spec = make_preprocessing('pretrained_weights_transforms', weights)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            torch.save({'architecture': 'shufflenet_v2_x1_0', 'backend': 'torchvision_shufflenet',
                        'classes': ['x', 'y'], 'pretrained_weights': IDENTIFIER,
                        'preprocessing': spec, 'pretrained_source': {'url': weights.url},
                        'state_dict': model.state_dict()}, path)
            with patch('torch.hub.load_state_dict_from_url', side_effect=AssertionError('network')):
                restored, _, _ = load_checkpoint(path, 'cpu')
            self.assertEqual(state_digest(restored), state_digest(model))

    def test_budget_loader_stops_without_silent_partial_completion(self):
        BudgetLoader.deadline = time.time() - 1
        try:
            loader = BudgetLoader(TensorDataset(torch.ones(2, 1)), batch_size=1)
            with self.assertRaises(BudgetExpired):
                next(iter(loader))
        finally:
            BudgetLoader.deadline = float('inf')


if __name__ == '__main__':
    unittest.main()
