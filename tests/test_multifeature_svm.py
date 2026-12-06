from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torchvision.transforms import ToTensor, CenterCrop, Compose
import yaml

from src.classifier_screen import build_classifier, infer, probabilities, verify_prediction_reload
from src.common import sha256, write_json
from src.fusion import normalized_features
from src.svm_search import main
from src.evaluate import save_validation


class MultifeatureSvmTests(unittest.TestCase):
    def test_real_fit_export_image_reload_and_legacy_single_encoder(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'images').mkdir()
            classes = ['red', 'green', 'blue']
            labels = [i % 3 for i in range(15)]
            tensors = []
            for index, label in enumerate(labels):
                pixels = np.full((8, 8, 3), 15, dtype=np.uint8)
                pixels[:, :, label] = 150 + index
                image = Image.fromarray(pixels)
                image.save(root/'images'/f'{index}.png')
                tensors.append(ToTensor()(image))
            images = torch.stack(tensors)
            records = pd.DataFrame({'id': [f'i{i}' for i in range(15)],
                                    'file_path': [f'{i}.png' for i in range(15)],
                                    'label': [classes[i] for i in labels]})
            records.to_csv(root/'train.csv', index=False)
            pd.DataFrame({'label': classes}).to_csv(root/'classes.csv', index=False)
            records.iloc[:9][['id']].to_csv(root/'train_ids.csv', index=False)
            records.iloc[9:][['id']].to_csv(root/'val_ids.csv', index=False)
            metadata = {'manifest_sha256': {name: sha256(root/f'{name}.csv') for name in ['train', 'classes']},
                        'split_sha256': {name: sha256(root/name) for name in ['train_ids.csv', 'val_ids.csv']},
                        'train_rows': 9, 'validation_rows': 6}
            write_json(root/'metadata.json', metadata)
            source, policy = {'identifier': 'test-only'}, {'policy': 'test-only'}

            def restore(checkpoint, device):
                matrix = checkpoint['projection']
                projection = nn.Linear(3, len(matrix), bias=False)
                projection.weight.data.copy_(matrix)
                return SimpleNamespace(encoder=nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), projection).eval()), Compose([CenterCrop(8), ToTensor()]), checkpoint

            specs, encoders, blocks = [], [], []
            for index, matrix in enumerate([torch.eye(3), torch.tensor([[1., .3, .2], [.2, 1., .4]])]):
                cache = root/f'component{index}'
                cache.mkdir()
                checkpoint = {'classes': classes, 'split_metadata': metadata, 'preprocessing': policy,
                              'pretrained_source': source, 'projection': matrix}
                torch.save(checkpoint, cache/'best.pt')
                encoder, _, _ = restore(checkpoint, torch.device('cpu'))
                with torch.no_grad():
                    features = encoder.encoder(images)
                blocks.append(features)
                encoders.append(checkpoint)
                torch.save({'classes': classes, 'split_metadata': metadata, 'preprocessing': policy, 'source': source,
                            'batches': {'train': (features[:9], torch.tensor(labels[:9]), records.id.iloc[:9].tolist()),
                                        'validation': (features[9:], torch.tensor(labels[9:]), records.id.iloc[9:].tolist())}}, cache/'features.pt')
                specs.append({'checkpoint': str(cache/'best.pt'), 'cache_directory': str(cache), 'cache_format': 'features_pt'})
            reference = records.iloc[9:][['id', 'label']].rename(columns={'label': 'true_label'})
            reference['pred_label'] = reference.true_label
            reference.to_csv(root/'reference.csv', index=False)
            config = {'data': {'directory': str(root), 'split_directory': str(root)}, 'components': specs,
                      'reference_predictions': str(root/'reference.csv'), 'reference_run': 'test-only',
                      'seed': 42, 'cpu_threads': 1, 'folds': 3, 'C_values': [.1, 1.],
                      'scaling': ['none'], 'class_weights': [None]}
            (root/'config.yaml').write_text(yaml.safe_dump(config))
            output = root/'run'
            output.mkdir()
            rows = []
            with patch('sys.argv', ['svm_search', '--config', str(root/'config.yaml'), '--run-id', 'test-only', '--owner', 'test']), \
                    patch('src.svm_search.reserve_run', return_value=(output, {'commit': 'test-only', 'dirty': False})), \
                    patch('src.svm_search.snapshot_sources'), patch('src.svm_search.append_result', side_effect=rows.append):
                main()
            bundle = joblib.load(output/'best_bundle.joblib')
            self.assertEqual(rows[0]['status'], 'completed')
            self.assertEqual(bundle['component_dimensions'], [3, 2])
            expected = probabilities(bundle['classifier'], normalized_features([b[9:] for b in blocks]).double().numpy(), 3)
            with patch('src.classifier_screen.restore', side_effect=restore):
                ids, actual = infer(bundle, records.iloc[9:], root/'images', torch.device('cpu'), 2,
                                      feature_output_path=output/'fresh_features.pt')
                self.assertEqual(ids, records.id.iloc[9:].tolist())
                # Actual-image float32 features can round differently by batch size.
                # Keep labels exact and probabilities within float32 precision.
                np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)
                _, context_actual = infer(bundle, records.iloc[9:], root/'images', torch.device('cpu'), 2, crop_view='low')
                np.testing.assert_array_equal(context_actual.argmax(1), expected.argmax(1))
                np.testing.assert_allclose(context_actual, expected, rtol=0, atol=1e-7)
                with self.assertRaisesRegex(ValueError, 'original center policy'):
                    infer(bundle, records.iloc[9:], root/'images', torch.device('cpu'), 2,
                           feature_output_path=output/'invalid-view.pt', crop_view='high')
                fresh = torch.load(output/'fresh_features.pt', weights_only=True)
                self.assertEqual(fresh['ids'], ids)
                self.assertEqual(fresh['component_dimensions'], [3, 2])
                self.assertEqual(fresh['source_checkpoint_sha256'], [sha256(Path(s['checkpoint'])) for s in specs])
                torch.testing.assert_close(normalized_features(fresh['blocks']), normalized_features([b[9:] for b in blocks]))
                (output/'fresh').mkdir()
                save_validation(output/'fresh', ids, np.asarray(labels[9:]), actual, classes)
                verified = verify_prediction_reload(output/'val_predictions.csv', output/'fresh/val_predictions.csv',
                                                      records.iloc[9:], classes, output/'best_bundle.joblib')
                self.assertTrue(verified['all_validation_labels_match'])
                verified['fresh_feature_cache_sha256'] = sha256(output/'fresh_features.pt')
                write_json(output/'fresh/verification.json', verified)
                from src.embedding_lda import run as run_lda
                lda_output = root/'lda'
                lda_output.mkdir()
                lda_config = {'cpu_threads': 1, 'feature_config': str(root/'config.yaml'),
                              'fresh_features': str(output/'fresh_features.pt'),
                              'fresh_verification': str(output/'fresh/verification.json'),
                              'origin_bundle': str(output/'best_bundle.joblib'),
                              'reference_predictions': str(root/'reference.csv')}
                lda_metrics = run_lda(lda_config, lda_output, {'commit': 'test-only', 'dirty': False})
                self.assertTrue(lda_metrics['all_validation_labels_match'])
                self.assertEqual(lda_metrics['feature_dimensions'], 5)
                invalid = {**bundle, 'component_dimensions': [2, 3]}
                with self.assertRaisesRegex(ValueError, 'dimensions differ'):
                    infer(invalid, records.iloc[9:], root/'images', torch.device('cpu'), 2)
                old_classifier = build_classifier('linear_svm').fit(normalized_features([blocks[0][:9]]).double().numpy(), labels[:9])
                legacy = {'normalization': 'per_image_l2', 'encoder_checkpoint': encoders[0], 'feature_dimensions': 3,
                          'classes': classes, 'split_metadata': metadata, 'classifier': old_classifier}
                _, actual_old = infer(legacy, records.iloc[9:], root/'images', torch.device('cpu'), 2)
                expected_old = probabilities(old_classifier, normalized_features([blocks[0][9:]]).double().numpy(), 3)
                np.testing.assert_array_equal(actual_old.argmax(1), expected_old.argmax(1))
                np.testing.assert_allclose(actual_old, expected_old, rtol=0, atol=1e-7)
