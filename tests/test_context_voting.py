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
                                'checkpoint_sha256': sha256(path), 'predictions': str(source/f'model{index}_val.csv')})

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
            for member, probabilities in zip(members, center):
                frame = pd.DataFrame(probabilities, columns=['p_'+label for label in classes])
                frame.insert(0, 'true_label', records.label.tolist())
                frame.insert(0, 'id', records.id.tolist())
                frame.to_csv(member['predictions'], index=False)
                member['predictions_sha256'] = sha256(Path(member['predictions']))
            write_json(source/'manifest.json', base)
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
                from src.category_voting import predict as predict_category
                category_args = SimpleNamespace(manifest=source/'manifest.json', data_dir=root,
                    output=root/'category_prediction.csv', mode='weighted', batch_size=2, cpu_threads=1)
                predict_category(category_args)
                category_actual = pd.read_csv(category_args.output)
                category_expected = pd.read_csv(fresh_dir/'weighted/val_predictions.csv').set_index('id').loc[['c', 'a', 'b']]
                self.assertEqual(category_actual.label.tolist(), category_expected.pred_label.tolist())
                from src.category_voting import verify_images as verify_category
                verify_args = SimpleNamespace(manifest=source/'manifest.json', output_dir=root/'reused_category',
                    cpu_threads=1, batch_size=2, reuse_verified_dirs=[source])
                with patch('src.category_voting.load_training_records', return_value=(None, records, classes, metadata)), \
                        patch('src.category_voting.infer_members', side_effect=AssertionError('must reuse verified image outputs')):
                    verify_category(verify_args)
                reused_proof = json.loads((verify_args.output_dir/'verification.json').read_text())
                self.assertTrue(reused_proof['all_member_labels_match'])
                self.assertTrue(reused_proof['reused_verified_source_sha256'])
                from src.augmented_predict import infer_variant, neural_image_views
                augmented_dir = root/'augmented'
                augmented_dir.mkdir()
                model, transform, selected = reload_model(Path(members[0]['checkpoint']), torch.device('cpu'))
                _, _, neural_views = neural_image_views(model, transform, records, root/'images', classes, 2)
                neural_tta = (neural_views[0].astype(float)+neural_views[1].astype(float))/2
                self.assertFalse(np.allclose(center.mean(0), weighted_probabilities(center, weights)))
                for reference_mode in ['equal', 'weighted']:
                    selected['config'] = {'inference': {'reference_manifest': str(source/'manifest.json'),
                        'reference_manifest_sha256': sha256(source/'manifest.json'),
                        'reference_mode': reference_mode, 'new_tta_weight': .5}}
                    torch.save(selected, augmented_dir/'best.pt')
                    write_json(augmented_dir/'verification.json', {'full_image_labels_match_all_variants': True,
                        'checkpoint_sha256': sha256(augmented_dir/'best.pt')})
                    with patch('src.augmented_predict.load_checkpoint', side_effect=reload_model):
                        actual_values = infer_variant(augmented_dir, records, root/'images', classes, 'ensemble', 2)
                    reference_values = pd.read_csv(fresh_dir/reference_mode/'val_predictions.csv')[['p_'+name for name in classes]].to_numpy()
                    np.testing.assert_allclose(actual_values, .5*neural_tta+.5*reference_values, rtol=0, atol=1e-5)
                recovered_output = root/'recovered'
                recovered_output.mkdir()
                recovered_config = {**config, 'completed_view_recovery': {'directory': str(output),
                    'progress_sha256': sha256(output/'progress.json'),
                    'view_sha256': {'low': sha256(output/'low_member_probabilities.npz')}}}
                recovered_metrics = evaluate(recovered_config, recovered_output, {'commit': 'recovery-test', 'dirty': False})
                self.assertEqual(recovered_metrics['variants']['weighted']['correct'], metrics['variants']['weighted']['correct'])
                self.assertEqual(sha256(recovered_output/'low_member_probabilities.npz'), sha256(output/'low_member_probabilities.npz'))
                from src.temperature_voting import train as train_temperature, combine_context
                fitting = pd.DataFrame({'id': [f'f{i}' for i in range(30)], 'file_path': ['unused']*30,
                                        'label': [classes[i % 2] for i in range(30)]})
                folds = []
                for fold_index in range(3):
                    heldout = np.flatnonzero(np.arange(30) % 3 == fold_index)
                    folds.append({'fitting_ids': fitting.id.iloc[np.setdiff1d(np.arange(30), heldout)].tolist(),
                                  'heldout_ids': fitting.id.iloc[heldout].tolist()})
                write_json(source/'fitting_oof_folds.json', folds)
                for index, member in enumerate(members):
                    targets = np.arange(30) % 2
                    correct = np.arange(30) % (index+4) != 0
                    true_p = np.where(correct, .97 if index == 0 else .65, .02 if index == 0 else .35)
                    values = np.empty((30, 2))
                    values[np.arange(30), targets] = true_p
                    values[np.arange(30), 1-targets] = 1-true_p
                    frame = pd.DataFrame(values, columns=['p_'+label for label in classes])
                    frame.insert(0, 'true_label', fitting.label.tolist())
                    frame.insert(0, 'id', fitting.id.tolist())
                    frame.to_csv(source/f'{member["name"]}_fitting_oof_predictions.csv', index=False)
                calibration_output = root/'calibration'
                calibration_output.mkdir()
                calibration_config = {**config, 'reference_predictions': str(fresh_dir/'weighted/val_predictions.csv')}
                with patch('src.temperature_voting.load_training_records', return_value=(fitting, records, classes, metadata)):
                    calibrated = train_temperature(calibration_config, calibration_output, {'commit': 'test-only', 'dirty': False})
                    self.assertTrue(calibrated['all_variants_verified'])
                    combined_output = root/'combined'
                    combined_output.mkdir()
                    combined_config = {**calibration_config, 'calibration_directory': str(calibration_output),
                                       'context_directory': str(output),
                                       'reference_predictions': str(output/'weighted/val_predictions.csv')}
                    combined = combine_context(combined_config, combined_output, {'commit': 'test-only', 'dirty': False})
                    self.assertTrue(combined['all_variants_verified'])
                for candidate in [calibration_output, combined_output]:
                    args.manifest = candidate/'temperature_global/manifest.json'
                    args.output = root/(candidate.name+'_prediction.csv')
                    predict(args)
                    actual_calibrated = pd.read_csv(args.output)
                    expected_calibrated = pd.read_csv(candidate/'temperature_global/val_predictions.csv').set_index('id').loc[['c', 'a', 'b']]
                    self.assertEqual(actual_calibrated.id.tolist(), ['c', 'a', 'b'])
                    self.assertEqual(actual_calibrated.label.tolist(), expected_calibrated.pred_label.tolist())
                # A changed source manifest cannot silently alter the saved model.
                (source/'manifest.json').write_text((source/'manifest.json').read_text()+' ')
                args.output = root/'another.csv'
                with self.assertRaisesRegex(ValueError, 'manifest changed'):
                    predict(args)
