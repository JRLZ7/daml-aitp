import tempfile
from pathlib import Path
import unittest

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold

from src.classifier_screen import build_classifier, probabilities


class ClassifierScreenTests(unittest.TestCase):
    def test_fixed_families_fit_export_probabilities_and_round_trip(self):
        rng = np.random.default_rng(42)
        values = rng.normal(size=(45, 8))
        values /= np.linalg.norm(values, axis=1, keepdims=True)
        targets = np.arange(45) % 3
        for name in ['linear_svm', 'rbf_svm', 'ridge', 'extra_trees', 'knn5', 'knn15']:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                model = build_classifier(name)
                if name in ['linear_svm', 'rbf_svm', 'ridge']:
                    self.assertFalse(model.ensemble)
                    self.assertIsInstance(model.cv, StratifiedKFold)
                    self.assertEqual(model.cv.n_splits, 3)
                    self.assertTrue(model.cv.shuffle)
                    self.assertEqual(model.cv.random_state, 42)
                model.fit(values, targets)
                expected = probabilities(model, values[:9], 3)
                path = Path(directory) / 'model.joblib'
                joblib.dump(model, path)
                actual = probabilities(joblib.load(path), values[:9], 3)
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
                self.assertEqual(actual.shape, (9, 3))

    def test_unknown_model_is_rejected(self):
        with self.assertRaises(ValueError):
            build_classifier('unplanned-grid-candidate')


if __name__ == '__main__':
    unittest.main()
