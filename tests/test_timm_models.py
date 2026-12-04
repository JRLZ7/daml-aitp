import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch import nn

from src.timm_models import (SOURCES, TimmSceneClassifier, input_policy,
                             restore, state_digest, prepare_model)


class TimmCheckpointTests(unittest.TestCase):
    def test_targeted384_policy_and_weight_hash_gate(self):
        from src.timm_models import SOURCE_DETAILS
        from src.common import sha256
        identifier = 'convnext_base.fb_in22k_ft_in1k_384'
        audited = SOURCE_DETAILS[identifier]
        self.assertEqual(SOURCES[identifier], '2b2698d86523262ca8065d0957c7f80d963bb43f')
        model = TimmSceneClassifier(identifier, audited['model_config'], 2)
        transform, spec = input_policy(model)
        self.assertEqual(spec['data_config']['crop_mode'], 'squash')
        self.assertEqual(tuple(transform(Image.new('RGB', (333, 190))).shape), (3, 384, 384))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'config.json').write_text(json.dumps(audited['model_config']))
            (root/'README.md').write_text('synthetic source metadata')
            (root/'model.safetensors').write_bytes(b'corrupt weights')
            details = {**audited, 'file_sha256': {name: sha256(root/name) for name in ['config.json', 'README.md']}}
            details['file_sha256']['model.safetensors'] = '0'*64
            with patch.dict(SOURCE_DETAILS, {identifier: details}), \
                    patch('huggingface_hub.hf_hub_download', side_effect=lambda repo, name, **kwargs: str(root/name)), \
                    patch('safetensors.torch.load_file', side_effect=AssertionError('must not deserialize')):
                with self.assertRaisesRegex(ValueError, 'Pinned model.safetensors'):
                    prepare_model(identifier, 2)

    def test_convnextv2_restores_offline_with_its_pinned_source_and_policy(self):
        identifier = 'convnextv2_base.fcmae_ft_in22k_in1k'
        config = {'architecture': 'convnextv2_base', 'num_classes': 1000,
                  'num_features': 1024,
                  'pretrained_cfg': {'input_size': [3, 224, 224],
                                     'test_input_size': [3, 288, 288],
                                     'interpolation': 'bicubic', 'crop_pct': .875,
                                     'test_crop_pct': 1., 'crop_mode': 'center',
                                     'mean': [.485, .456, .406], 'std': [.229, .224, .225]}}
        torch.set_num_threads(2)
        model = TimmSceneClassifier(identifier, config, 2)
        transform, spec = input_policy(model)
        checkpoint = {'architecture': 'convnextv2_base', 'classes': ['a', 'b'],
                      'pretrained_weights': identifier, 'preprocessing': spec,
                      'state_dict': model.state_dict(),
                      'pretrained_source': {'identifier': identifier,
                                           'revision': SOURCES[identifier], 'model_config': config}}
        with patch('huggingface_hub.hf_hub_download', side_effect=AssertionError('network')):
            loaded, restored, _ = restore(checkpoint, torch.device('cpu'))
        self.assertEqual(state_digest(model), state_digest(loaded))
        picture = Image.new('RGB', (333, 190), 'gray')
        self.assertTrue(torch.equal(transform(picture), restored(picture)))

    def test_saved_policy_matches_published_transform_and_rejects_changes(self):
        # Exercise real timm construction/transforms without a network download.
        identifier = 'convnext_base.fb_in22k_ft_in1k'
        config = {'architecture': 'convnext_base', 'num_classes': 1000,
                  'num_features': 1024,
                  'pretrained_cfg': {'input_size': [3, 224, 224],
                                     'test_input_size': [3, 288, 288],
                                     'interpolation': 'bicubic', 'crop_pct': .875,
                                     'test_crop_pct': 1., 'crop_mode': 'center',
                                     'mean': [.485, .456, .406], 'std': [.229, .224, .225]}}
        torch.set_num_threads(2)
        model = TimmSceneClassifier(identifier, config, 2)
        transform, spec = input_policy(model)
        image = Image.new('RGB', (333, 190), (12, 93, 181))
        self.assertEqual(transform(image).shape, (3, 288, 288))
        checkpoint = {'architecture': 'convnext_base', 'classes': ['a', 'b'],
                      'pretrained_weights': identifier, 'preprocessing': spec,
                      'state_dict': model.state_dict(),
                      'pretrained_source': {'identifier': identifier,
                                           'revision': SOURCES[identifier],
                                           'model_config': config}}
        # Any hidden attempt to fetch pretrained assets must fail.
        with patch('huggingface_hub.hf_hub_download', side_effect=AssertionError('network')):
            loaded, restored, _ = restore(checkpoint, torch.device('cpu'))
        self.assertTrue(torch.equal(transform(image), restored(image)))
        self.assertEqual(state_digest(model), state_digest(loaded))
        invalid = copy.copy(checkpoint)
        invalid['preprocessing'] = copy.deepcopy(spec)
        invalid['preprocessing']['data_config']['input_size'] = [3, 224, 224]
        with self.assertRaisesRegex(ValueError, 'preprocessing'):
            restore(invalid, torch.device('cpu'))
        invalid = copy.copy(checkpoint)
        invalid['pretrained_source'] = {**checkpoint['pretrained_source'], 'revision': 'unpinned'}
        with self.assertRaisesRegex(ValueError, 'source'):
            restore(invalid, torch.device('cpu'))

    def test_digest_detects_frozen_buffer_changes(self):
        module = nn.BatchNorm2d(2)
        original = state_digest(module)
        module.running_mean[0] = 1.
        self.assertNotEqual(original, state_digest(module))


if __name__ == '__main__':
    unittest.main()
