from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
import torch
from torch import nn
from torchvision.transforms import ToTensor

from src.fusion import align_batch, export_coefficients, infer, normalized_features


class FusionTests(unittest.TestCase):
    def test_fine_tuned_cache_requires_exact_encoder_checkpoint(self):
        from src.common import sha256
        from src.fusion import load_component
        classes, metadata, policy, source = ['a', 'b'], {'split': 'same'}, {'policy': 'same'}, {'weights': 'same'}
        records = pd.DataFrame({'id': ['i1', 'i2'], 'label': classes})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'best.pt'
            torch.save({'classes': classes, 'split_metadata': metadata, 'preprocessing': policy,
                        'pretrained_source': source}, checkpoint)
            cache = {'classes': classes, 'split_metadata': metadata, 'preprocessing': policy,
                     'source': source, 'encoder_checkpoint_sha256': sha256(checkpoint),
                     'batches': {'train': (torch.ones(1, 3), torch.tensor([0]), ['i1']),
                                 'validation': (torch.ones(1, 3), torch.tensor([1]), ['i2'])}}
            torch.save(cache, root / 'features.pt')
            spec = {'checkpoint': str(checkpoint), 'cache_directory': str(root),
                    'cache_format': 'features_pt', 'require_checkpoint_hash': True}
            load_component(spec, records.iloc[:1], records.iloc[1:], classes, metadata)
            cache['encoder_checkpoint_sha256'] = 'different-fine-tuned-encoder'
            torch.save(cache, root / 'features.pt')
            with self.assertRaisesRegex(ValueError, 'different encoder checkpoint'):
                load_component(spec, records.iloc[:1], records.iloc[1:], classes, metadata)

    def test_complete_cached_suite_exports_both_representations_and_records_six_fits(self):
        import json
        import yaml
        from src.common import sha256, write_json
        from src.fusion import train
        source_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'experiments/notes').mkdir(parents=True)
            header = (source_root / 'experiments/results.csv').read_text().splitlines()[0]
            (root / 'experiments/results.csv').write_text(header + '\n')
            run_id = 'test-fusion-suite'
            (root / f'experiments/notes/{run_id}.md').write_text('Synthetic test-only pre-run note')
            classes = ['z', 'x', 'y']
            labels = [i % 3 for i in range(15)]
            records = pd.DataFrame({'id': [f'i{i}' for i in range(15)],
                                    'file_path': [f'{i}.jpg' for i in range(15)],
                                    'label': [classes[i] for i in labels]})
            records.to_csv(root / 'train.csv', index=False)
            pd.DataFrame({'label': classes}).to_csv(root / 'classes.csv', index=False)
            records.iloc[:9][['id']].to_csv(root / 'train_ids.csv', index=False)
            records.iloc[9:][['id']].to_csv(root / 'val_ids.csv', index=False)
            metadata = {'manifest_sha256': {name: sha256(root / f'{name}.csv') for name in ['train', 'classes']},
                        'split_sha256': {name: sha256(root / name) for name in ['train_ids.csv', 'val_ids.csv']},
                        'train_rows': 9, 'validation_rows': 6}
            write_json(root / 'metadata.json', metadata)
            policy, source = {'policy': 'synthetic-test'}, {'identifier': 'synthetic-test'}
            specs = []
            torch.manual_seed(42)
            for index, format_name in enumerate(['split_pooled', 'features_pt']):
                cache_dir = root / f'component{index}'
                model_dir = root / f'component{index}-control'
                cache_dir.mkdir()
                model_dir.mkdir()
                checkpoint = {'architecture': 'test-only', 'classes': classes, 'split_metadata': metadata,
                              'pretrained_weights': f'test-only-{index}', 'pretrained_source': source,
                              'preprocessing': policy, 'state_dict': {}}
                torch.save(checkpoint, model_dir / 'best.pt')
                # No course images, labels or real run files are used by this fixture.
                features = torch.nn.functional.one_hot(torch.tensor(labels), 3).float() + torch.rand(15, 3) * .05
                batches = {'train': (features[:9], torch.tensor(labels[:9]), records.id.iloc[:9].tolist()),
                           'validation': (features[9:], torch.tensor(labels[9:]), records.id.iloc[9:].tolist())}
                if format_name == 'split_pooled':
                    write_json(cache_dir / 'activation_cache.json', {'classes': classes, 'split_metadata': metadata,
                                                                    'preprocessing': policy, 'pretrained_source': source})
                    write_json(model_dir / 'metrics.json', {'parent_run': cache_dir.name,
                                                            'checkpoint_sha256': sha256(model_dir / 'best.pt')})
                    for name, batch in batches.items():
                        torch.save(batch, cache_dir / f'{name}_pooled.pt')
                else:
                    torch.save({'classes': classes, 'split_metadata': metadata, 'preprocessing': policy,
                                'source': source, 'batches': batches}, cache_dir / 'features.pt')
                specs.append({'checkpoint': str(model_dir / 'best.pt'), 'cache_directory': str(cache_dir),
                              'cache_format': format_name})
            config = {'data': {'directory': str(root), 'split_directory': str(root)}, 'components': specs,
                      'head': {'C_values': [1., 10., 100.], 'max_iter': 2000, 'tol': 1e-4, 'seed': 42,
                               'cpu_threads': 2, 'normalization': 'per_image_per_component_l2',
                               'selection': 'accuracy_then_log_loss_then_smaller_C'}}
            config_path = root / 'config.yaml'
            config_path.write_text(yaml.safe_dump(config))
            provenance = {'commit': 'test-only', 'dirty': False}
            with patch('src.fusion.ROOT', root), patch('src.finetune.ROOT', root), \
                    patch('src.train.ROOT', root), patch('src.finetune.git_state', return_value=provenance):
                train(SimpleNamespace(config=config_path, run_id=run_id, owner='unit-test'))
            output = root / 'outputs' / run_id
            selection = json.loads((output / 'selection.json').read_text())
            self.assertEqual(set(selection), {'control', 'fusion'})
            for name, count in [('control', 1), ('fusion', 2)]:
                artifact = torch.load(output / f'{name}-best.pt', weights_only=True)
                self.assertEqual(artifact['classes'], classes)
                self.assertEqual(len(artifact['component_checkpoints']), count)
                self.assertEqual(artifact['head_state']['weight'].dtype, torch.float64)
            results = pd.read_csv(root / 'experiments/results.csv')
            self.assertEqual(len(results), 6)
            self.assertTrue((results['status'] == 'completed').all())
            self.assertTrue(results['run_id'].is_unique)

    def test_aligns_feature_ids_and_checks_targets(self):
        records = pd.DataFrame({'id': ['01', '02'], 'label': ['x', 'y']})
        batch = (torch.tensor([[3., 4.], [1., 2.]]), torch.tensor([1, 0]), ['02', '01'])
        aligned = align_batch(batch, records, ['x', 'y'])
        torch.testing.assert_close(aligned, torch.tensor([[1., 2.], [3., 4.]]))
        with self.assertRaisesRegex(ValueError, 'target mapping'):
            align_batch((batch[0], torch.tensor([0, 1]), batch[2]), records, ['x', 'y'])
        with self.assertRaisesRegex(ValueError, 'IDs'):
            align_batch((batch[0], batch[1], ['01', '01']), records, ['x', 'y'])

    def test_normalization_is_per_image_and_per_block_without_fitted_statistics(self):
        a = torch.tensor([[3., 4.], [8., 6.]])
        b = torch.tensor([[1., 2., 2.], [2., 1., 2.]])
        actual = normalized_features([a, b])
        torch.testing.assert_close(actual[:, :2].norm(dim=1), torch.ones(2))
        torch.testing.assert_close(actual[:, 2:].norm(dim=1), torch.ones(2))
        torch.testing.assert_close(actual, normalized_features([a * 10, b * .1]))
        torch.testing.assert_close(actual[:1], normalized_features([a[:1], b[:1]]))
        for invalid in [torch.zeros(2, 2), torch.full((2, 2), float('nan'))]:
            with self.assertRaises(ValueError):
                normalized_features([invalid])

    def test_exported_binary_and_multiclass_coefficients_preserve_probabilities(self):
        rng = np.random.default_rng(42)
        features = normalized_features([torch.from_numpy(rng.normal(size=(30, 4))).float(),
                                        torch.from_numpy(rng.normal(size=(30, 3))).float()])
        for count in [2, 3]:
            labels = np.arange(len(features)) % count
            estimator = LogisticRegression(C=10, max_iter=1000).fit(features.double().numpy(), labels)
            state, probabilities = export_coefficients(estimator, features, count)
            self.assertEqual(state['weight'].dtype, torch.float64)
            np.testing.assert_allclose(probabilities, estimator.predict_proba(features.double().numpy()), atol=1e-10)

    def test_full_inference_uses_each_components_transform_and_shared_id_order(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new('RGB', (8, 10), 'red').save(root / 'red.png')
            Image.new('RGB', (10, 8), 'green').save(root / 'green.png')
            records = pd.DataFrame({'id': ['second', 'first'], 'file_path': ['green.png', 'red.png']})
            component = {'classes': ['x', 'y'], 'split_metadata': {'identity': 'test'}}
            artifact = {'architecture': 'frozen_feature_fusion', 'classes': ['x', 'y'],
                        'split_metadata': component['split_metadata'],
                        'component_checkpoints': [component, component],
                        'normalization': {'policy': 'per_image_per_component_l2', 'eps': 1e-12,
                                          'dimensions': [3, 3]},
                        'head_state': {'weight': torch.tensor([[1., 0., 0., 1., 0., 0.],
                                                              [0., 1., 0., 0., 1., 0.]], dtype=torch.float64),
                                       'bias': torch.zeros(2, dtype=torch.float64)}}

            def restore_toy(checkpoint, device):
                model = nn.Module()
                model.encoder = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
                return model.to(device), ToTensor(), checkpoint

            with patch('src.fusion.restore', side_effect=restore_toy) as restore:
                ids, probabilities = infer(artifact, records, root, 'cpu', 1)
            self.assertEqual(restore.call_count, 2)
            self.assertEqual(ids, ['second', 'first'])
            self.assertEqual(probabilities.argmax(1).tolist(), [1, 0])
            np.testing.assert_allclose(probabilities.sum(1), np.ones(2))


if __name__ == '__main__':
    unittest.main()
