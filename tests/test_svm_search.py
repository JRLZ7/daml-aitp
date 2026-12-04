import unittest
from unittest.mock import patch

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from src.classifier_screen import probabilities
from src.svm_search import estimator, search


class SvmSearchTests(unittest.TestCase):
    def test_fitting_cv_selection_and_calibrated_pipeline(self):
        values, targets = make_classification(n_samples=90, n_features=12,
                                              n_informative=8, n_classes=3, random_state=42)
        folds = list(StratifiedKFold(3, shuffle=True, random_state=42).split(values, targets))
        candidates = [{'C': c, 'scaling': scaling, 'class_weight': None}
                      for c in (.1, 1.) for scaling in ('none', 'standardize_l2')]
        winner, rows = search(values, targets, folds, candidates)
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row['cv_examples'] == 90 for row in rows))
        self.assertEqual(winner['cv_accuracy'], max(row['cv_accuracy'] for row in rows))
        settings = {key: winner[key] for key in ('C', 'scaling', 'class_weight')}
        model = CalibratedClassifierCV(estimator(settings), cv=folds, ensemble=False).fit(values, targets)
        predicted = probabilities(model, values, 3)
        self.assertEqual(predicted.shape, (90, 3))
        # Scaling is fitted by each training pipeline, never on held-out samples.
        model = estimator({'C': 1., 'scaling': 'standardize_l2', 'class_weight': None})
        training, heldout = folds[0]
        model.fit(values[training], targets[training])
        np.testing.assert_allclose(model['scale']['standardize'].mean_, values[training].mean(0))
        self.assertFalse(np.allclose(values[training].mean(0), values.mean(0)))

    def test_unconverged_settings_are_not_selected(self):
        values, targets = make_classification(n_samples=90, n_features=12, random_state=42)
        folds = list(StratifiedKFold(3, shuffle=True, random_state=42).split(values, targets))
        with patch('src.svm_search.estimator', return_value=LinearSVC(max_iter=1, random_state=42)):
            with self.assertRaisesRegex(ValueError, 'No SVM candidate converged'):
                search(values, targets, folds, [{'C': 1., 'scaling': 'none', 'class_weight': None}])


if __name__ == '__main__':
    unittest.main()
