from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import json

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torchvision import transforms as T

from src.category_voting import save_comparison, weighted_probabilities
from src.common import sha256, write_json
from src.context_voting import combine_views, evaluate, predict
from src.voting import infer_members


class ContextVotingTests(unittest.TestCase):
    def test_normalize_each_view_before_averaging(self):
        views = [np.array([[[.99, .01]], [[.2, .8]]]), np.array([[[.1, .9]], [[.9, .1]]])]
        weights = np.array([[.9, .2], [.1, .8]])
        actual = combine_views(views, weights)['weighted']
        self.assertAlmostEqual(actual[0, 0], (.911/1.553 + .18/.44)/2)
        self.assertEqual(actual.argmax(1)[0], 1)
        self.assertEqual(weighted_probabilities(np.mean(views, 0), weights).argmax(1)[0], 0)

    def test_image_views_export_and_sample_order_prediction(self):
        class TinyScene(nn.Module):
            def __init__(self, matrix):
                super().__init__()
                self.encoder = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
                self.head = nn.Linear(3, 2, bias=False)
                self.head.weight.data.copy_(matrix)

            def forward(self, images):
                return self.head(self.encoder(images))

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'images').mkdir()
            for index, (height, width) in enumerate([(8, 16), (16, 8), (8, 8)]):
                pixels = np.zeros((height, width, 3), dtype=np.uint8)
                pixels[:, :, 0] = np.arange(width)*12
                pixels[:, :, 1] = np.arange(height)[:, None]*12
                pixels[:, :, 2] = 70
                Image.fromarray(pixels).save(root/'images'/f'{index}.png')
            classes, metadata = ['left', 'right'], {'split': 'synthetic-only'}
            records = pd.DataFrame({'id': ['a', 'b', 'c'], 'file_path': ['0.png', '1.png', '2.png'],
                                    'label': ['left', 'right', 'left']})
            weights = np.array([[.7, .4], [.3, .6]])
            source = root/'source'
            source.mkdir()
            members = []
            for index, matrix in enumerate([torch.tensor([[2., 0., -1.], [-1., 2., .5]]),
                                             torch.tensor([[0., 1., 1.], [1., 0., -1.]])]):
                path = source/f'model{index}.pt'
                torch.save({'classes': classes, 'split_metadata': metadata, 'matrix': matrix,
                            'preprocessing': {'policy': 'timm_published_eval',
                                              'data_config': {'crop_pct': 1., 'input_size': [3, 8, 8], 'crop_mode': 'center'}}}, path)
                members.append({'name': f'model{index}', 'backend': 'neural', 'checkpoint': str(path),
                                'checkpoint_sha256': sha256(path)})

            def reload_model(path, device):
                checkpoint = torch.load(path, weights_only=True)
                transform = T.Compose([T.Resize(8), T.CenterCrop(8), T.ToTensor()])
                return TinyScene(checkpoint['matrix']).eval(), transform, checkpoint

            write_json(source/'weights.json', {'weights': weights.tolist()})
            base = {'classes': classes, 'split_metadata': metadata, 'members': members, 'weights': weights.tolist(),
                    'weights_sha256': sha256(source/'weights.json'),
                    'config': {'data_directory': str(root), 'split_directory': str(root)}}
            write_json(source/'manifest.json', base)
            with patch('src.voting.load_checkpoint', side_effect=reload_model):
                center = np.asarray(infer_members(base, records, root/'images', 2))
            fresh_dir = source/'full-image-recheck'
            save_comparison(fresh_dir, records.id.tolist(), np.array([0, 1, 0]), center, weights, classes)
            np.savez_compressed(fresh_dir/'member_probabilities.npz', probabilities=center,
                                ids=np.asarray(records.id.tolist(), dtype=str), classes=np.asarray(classes),
                                checkpoint_sha256=np.asarray([member['checkpoint_sha256'] for member in members]))
            write_json(fresh_dir/'verification.json', {'all_member_labels_match': True, 'both_ensemble_labels_match': True,
                       'manifest_sha256': sha256(source/'manifest.json'), 'weights_sha256': sha256(source/'weights.json'),
                       'member_probabilities_sha256': sha256(fresh_dir/'member_probabilities.npz')})
            write_json(root/'audit.json', {'scope': 'synthetic-only'})
            config = {'cpu_threads': 1, 'batch_size': 2, 'data_directory': str(root), 'split_directory': str(root),
                      'base_manifest': str(source/'manifest.json'), 'center_probabilities': str(fresh_dir/'member_probabilities.npz'),
                      'center_verification': str(fresh_dir/'verification.json'), 'fitting_context_audit': str(root/'audit.json')}
            output = root/'run'
            output.mkdir()
            with patch('src.context_voting.load_training_records', return_value=(None, records, classes, metadata)), \
                    patch('src.voting.load_checkpoint', side_effect=reload_model):
                metrics = evaluate(config, output, {'commit': 'test-only', 'dirty': False})
                self.assertTrue(metrics['all_views_from_verified_or_reloaded_images'])
                self.assertEqual(set(metrics['variants']), {'equal', 'weighted'})
                self.assertTrue((output/'low_member_probabilities.npz').exists())
                reuse = json.loads((output/'identical_view_reuse.json').read_text())
                self.assertEqual([item['identical_square_images_reused'] for item in reuse], [1]*4)
                pd.DataFrame({'label': classes}).to_csv(root/'classes.csv', index=False)
                records[['id', 'file_path']].to_csv(root/'test.csv', index=False)
                pd.DataFrame({'id': ['c', 'a', 'b'], 'label': ['']*3}).to_csv(root/'sample_submission.csv', index=False)
                args = SimpleNamespace(manifest=output/'manifest.json', data_dir=root, output=root/'prediction.csv',
                                       mode='weighted', cpu_threads=1, batch_size=2)
                predict(args)
                actual = pd.read_csv(args.output)
                expected = pd.read_csv(output/'weighted/val_predictions.csv').set_index('id').loc[['c', 'a', 'b']]
                self.assertEqual(actual.id.tolist(), ['c', 'a', 'b'])
                self.assertEqual(actual.label.tolist(), expected.pred_label.tolist())
                # A changed source manifest cannot silently alter the saved model.
                (source/'manifest.json').write_text((source/'manifest.json').read_text()+' ')
                args.output = root/'another.csv'
                with self.assertRaisesRegex(ValueError, 'manifest changed'):
                    predict(args)
