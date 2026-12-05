import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
import torch
from PIL import Image
from torchvision.transforms import ToTensor

from src.final_refit import (check_hashes, check_probabilities, fit_head, fit_svm,
                             full_training, predict_final, SCOPE)
from src.fusion import normalized_features


class FinalRefitTests(unittest.TestCase):
    def test_actual_image_export_preserves_sample_order_and_protected_csv(self):
        from src.common import sha256, write_json
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, run, output = root/'data', root/'fit', root/'predict'
            (data/'images').mkdir(parents=True)
            run.mkdir()
            output.mkdir()
            classes, ids = ['x', 'y'], ['t0', 't1', 't2']
            pd.DataFrame({'label': classes}).to_csv(data/'classes.csv', index=False)
            pd.DataFrame({'id': ids, 'file_path': [x+'.png' for x in ids]}).to_csv(data/'test.csv', index=False)
            pd.DataFrame({'id': ids[::-1], 'label': ['']*3}).to_csv(data/'sample_submission.csv', index=False)
            for i, identifier in enumerate(ids):
                Image.new('RGB', (8, 8), (i*80, 100, 10)).save(data/'images'/f'{identifier}.png')
            model = torch.nn.Module()
            model.encoder = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
            model.head = torch.nn.Linear(3, 2)
            cp = run/'head.pt'
            torch.save({'state_dict': {'head.weight': model.head.weight.detach(),
                                      'head.bias': model.head.bias.detach()}}, cp)
            protected = root/'S005.csv'
            protected.write_bytes(b'id,label\r\noriginal,x\r\n')
            protected_bytes = protected.read_bytes()
            manifest = {'scope': SCOPE, 'rule': 'equal_mean_probabilities', 'classes': classes,
                        'split_metadata': {'original': True},
                        'config': {'cpu_threads': 1, 'batch_size': 2, 'data_directory': str(data)},
                        'members': [{'name': 'fixture', 'backend': 'neural', 'checkpoint': str(cp),
                                     'checkpoint_sha256': sha256(cp)}]}
            write_json(run/'manifest.json', manifest)
            write_json(run/'verification.json', {'all_classifier_reloads_match': True,
                       'manifest_sha256': sha256(run/'manifest.json')})
            write_json(run/'input_sha256.json', {str(protected): sha256(protected)})
            write_json(run/'fitting_membership.json', {'ids': ['fit', 'former_holdout']})
            destination = root/'new.csv'
            with patch('src.final_refit.load_checkpoint', return_value=(model, ToTensor(),
                       {'classes': classes, 'split_metadata': {'original': True}})):
                result = predict_final(run, output, destination)
            self.assertEqual(pd.read_csv(destination).id.tolist(), ids[::-1])
            self.assertEqual(result['rows'], 3)
            self.assertIsNone(result['independent_validation_accuracy'])
            self.assertEqual(protected.read_bytes(), protected_bytes)
            self.assertTrue((output/'fixture/test_features.pt').exists())
            write_json(output/'config.json', {'run_dir': str(run)})
            resumed = root/'resumed'
            resumed.mkdir()
            with patch('src.final_refit.load_checkpoint', return_value=(model, ToTensor(),
                       {'classes': classes, 'split_metadata': {'original': True}})):
                predict_final(run, resumed, root/'recovered.csv', output)
            self.assertEqual(destination.read_bytes(), (root/'recovered.csv').read_bytes())
            self.assertTrue((resumed/'fixture/recovery.json').exists())
            with self.assertRaises(ValueError):
                predict_final(run, output, destination)

    def test_former_holdout_included_but_test_overlap_rejected(self):
        fit = pd.DataFrame({'id': ['a', 'b'], 'label': ['x', 'y']})
        val = pd.DataFrame({'id': ['c', 'd'], 'label': ['y', 'x']})
        records, targets = full_training(fit, val, ['x', 'y'], ['test'])
        self.assertEqual(records.id.tolist(), ['a', 'b', 'c', 'd'])
        self.assertEqual(targets.tolist(), [0, 1, 1, 0])
        with self.assertRaises(ValueError):
            full_training(fit, val, ['x', 'y'], ['c'])
        with self.assertRaises(ValueError):
            full_training(fit, fit, ['x', 'y'], [])

    def test_svm_calibration_indices_rebuilt_for_larger_dataset_and_reload(self):
        generator = torch.Generator().manual_seed(1)
        values = torch.randn(24, 5, generator=generator)
        targets = np.tile([0, 1], 12)
        old_cv = list(StratifiedKFold(3).split(np.zeros(12), targets[:12]))
        bundle = {'classes': ['a', 'b'], 'split_metadata': {'split': 1},
                  'normalization': 'per_image_l2', 'feature_dimensions': 5,
                  'classifier': CalibratedClassifierCV(LinearSVC(C=.3, max_iter=10000),
                                                       cv=old_cv, ensemble=False)}
        model, messages = fit_svm(bundle, values, targets, ['a', 'b'], {'split': 1}, 42)
        self.assertIsInstance(model.cv, StratifiedKFold)
        self.assertEqual(model.estimator.C, .3)
        self.assertFalse(model.ensemble)
        self.assertIs(bundle['classifier'].cv, old_cv)
        covered = np.concatenate([held for _, held in model.cv.split(values, targets)])
        self.assertEqual(sorted(covered.tolist()), list(range(24)))
        self.assertEqual(messages, [])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.joblib'
            joblib.dump(model, path)
            x = normalized_features([values]).double().numpy()
            np.testing.assert_array_equal(model.predict_proba(x), joblib.load(path).predict_proba(x))

    def test_head_uses_all_rows_fixed_epochs_and_matches_serialized_logits(self):
        torch.set_num_threads(1)
        values = torch.randn(17, 4)
        targets = np.arange(17) % 3
        config = {'learning_rate': .001, 'weight_decay': .0001, 'head_batch_size': 8}
        head, history = fit_head(values, targets, config, 3, 42)
        same, _ = fit_head(values, targets, config, 3, 42)
        self.assertEqual([row['training_examples'] for row in history], [17, 17, 17])
        self.assertEqual([row['epoch'] for row in history], [1, 2, 3])
        self.assertFalse(any('val' in key for row in history for key in row))
        for key, value in head.state_dict().items():
            torch.testing.assert_close(value, same.state_dict()[key], rtol=0, atol=0)
        with torch.inference_mode():
            torch.testing.assert_close(head(values), torch.nn.functional.linear(
                values, head.state_dict()['weight'], head.state_dict()['bias']), rtol=0, atol=0)

    def test_changed_protected_file_and_invalid_probabilities_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'protected.csv'
            path.write_text('preserved')
            from src.common import sha256
            hashes = {str(path): sha256(path)}
            check_hashes(hashes)
            path.write_text('changed')
            with self.assertRaises(ValueError):
                check_hashes(hashes)
        check_probabilities(np.array([[.2, .8]]), 1, 2)
        for values in [np.array([[np.nan, .5]]), np.array([[.1, .2]]), np.array([[-.1, 1.1]])]:
            with self.assertRaises(ValueError):
                check_probabilities(values, 1, 2)


if __name__ == '__main__':
    unittest.main()
