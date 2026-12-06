import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import csv
import zipfile
import json

import numpy as np
import pandas as pd

from src.final_v2_blend import aligned_scores, blend


class FinalBlendTests(unittest.TestCase):
    def test_alignment_uses_ids_and_checks_truth(self):
        records = pd.DataFrame({'id': ['one', 'two'], 'label': ['a', 'b']})
        frame = pd.DataFrame({'id': ['two', 'one'], 'true_label': ['b', 'a'],
                              'pred_label': ['b', 'a'], 'p_a': [.2, .9], 'p_b': [.8, .1]})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'scores.csv'
            frame.to_csv(path, index=False)
            ordered, values = aligned_scores(path, records, ['a', 'b'])
            self.assertEqual(ordered.id.tolist(), ['one', 'two'])
            np.testing.assert_allclose(values, [[.9, .1], [.2, .8]])
            frame.loc[0, 'true_label'] = 'a'
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'labels differ'):
                aligned_scores(path, records, ['a', 'b'])

    def test_duplicate_and_invalid_distribution_rejected(self):
        records = pd.DataFrame({'id': ['one', 'two'], 'label': ['a', 'b']})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'scores.csv'
            frame = pd.DataFrame({'id': ['one', 'one'], 'true_label': ['a', 'b'],
                                  'pred_label': ['a', 'b'], 'p_a': [.9, .2], 'p_b': [.1, .8]})
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'IDs differ'):
                aligned_scores(path, records, ['a', 'b'])
            frame['id'] = ['one', 'two']
            frame.loc[0, 'p_a'] = 5
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'probability'):
                aligned_scores(path, records, ['a', 'b'])

    def test_probability_combination_preserves_distribution(self):
        baseline = np.array([[.6, .4], [.9, .1]])
        new = np.array([[.1, .9], [.5, .5]])
        result = blend(baseline, new, .5)
        np.testing.assert_allclose(result.sum(1), 1)
        self.assertEqual(result.argmax(1).tolist(), [1, 0])
        with self.assertRaises(ValueError):
            blend(baseline, new, 1.5)

    def test_missing_transfer_assets_leave_no_zip(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/share_s010_scores.py'
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'share.zip'
            result = subprocess.run([sys.executable, str(script), '--repo', folder, '--output', str(output)],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Missing local assets', result.stderr)
            self.assertFalse(output.exists())

    def test_synthetic_private_transfer_contains_only_scores(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/share_s010_scores.py'
        spec = importlib.util.spec_from_file_location('share_scores_fixture', script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            classes = [f'class{i}' for i in range(67)]
            data = root / 'data'
            data.mkdir()
            pd.DataFrame({'label': classes}).to_csv(data / 'classes.csv', index=False)
            validation = root / 'validation.csv'
            with validation.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['id', 'true_label', 'pred_label'] + ['p_' + c for c in classes])
                for index in range(1066):
                    winner = int(index >= 982)
                    writer.writerow([f'fixture_{index}', classes[0], classes[winner]] +
                                    [float(i == winner) for i in range(67)])
            members = root / 'fixture.npz'
            np.savez(members, probabilities=np.full((7, 1340, 67), 1/67),
                     ids=np.array([f'fixture_{i}' for i in range(1340)]), classes=np.array(classes))
            output = root / 'scores.zip'
            argv = ['share_s010_scores', '--repo', str(root), '--validation', str(validation),
                    '--members', str(members), '--output', str(output)]
            # Production hash remains pinned; only this synthetic archive uses a test digest.
            with mock.patch.object(module, 'MEMBER_SHA256', module.digest(members)), mock.patch.object(sys, 'argv', argv):
                module.main()
            with zipfile.ZipFile(output) as archive:
                self.assertEqual(set(archive.namelist()),
                                 {'E062_val_predictions.csv', 'S009_member_probabilities.npz', 'manifest.json'})
                manifest = json.loads(archive.read('manifest.json'))
                self.assertEqual(manifest['files']['S009_member_probabilities.npz'], module.digest(members))


if __name__ == '__main__':
    unittest.main()
