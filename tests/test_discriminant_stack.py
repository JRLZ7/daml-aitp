import unittest

import numpy as np
from sklearn.datasets import make_classification

from src.classifier_screen import probabilities
from src.discriminant_stack import estimator, prediction_features


class DiscriminantTests(unittest.TestCase):
    def test_probability_features_preserve_member_order_and_drop_redundant_coordinate(self):
        arrays = np.array([[[.2, .3, .5], [.1, .7, .2]], [[.1, .2, .7], [.5, .4, .1]]])
        np.testing.assert_allclose(prediction_features(arrays), [[.2, .3, .1, .2], [.1, .7, .5, .4]])
        self.assertEqual(prediction_features(arrays, drop_last=False).shape, (2, 6))
        with self.assertRaises(ValueError):
            prediction_features(arrays * 2)

    def test_both_regularized_discriminants_produce_valid_multiclass_probabilities(self):
        values, targets = make_classification(n_samples=180, n_features=30, n_informative=12,
                                              n_classes=3, random_state=42)
        for name in ['lda', 'qda', 'logistic', 'hist_gradient_boost']:
            with self.subTest(method=name):
                model = estimator(name).fit(values, targets)
                result = probabilities(model, values, 3)
                self.assertEqual(result.shape, (180, 3))
                self.assertTrue(np.isfinite(result).all())


if __name__ == '__main__':
    unittest.main()
