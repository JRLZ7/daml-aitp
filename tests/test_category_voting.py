import unittest

import numpy as np

from src.category_voting import learn_weights, weighted_probabilities, local_calibrated_clone


class CategoryVotingTests(unittest.TestCase):
    def test_saved_svm_recipe_rebuilds_calibration_indices_for_outer_subset(self):
        from sklearn.calibration import CalibratedClassifierCV
        from src.svm_search import estimator
        settings = {'C': 10., 'scaling': 'standardize_l2', 'class_weight': None}
        saved = CalibratedClassifierCV(estimator(settings), cv=[(np.arange(16), np.arange(16, 24))], ensemble=False)
        bundle = {'classifier': saved, 'classes': ['a', 'b'], 'split_metadata': {'test': 1},
                  'normalization': 'per_image_l2', 'feature_dimensions': 2}
        model = local_calibrated_clone(bundle, ['a', 'b'], {'test': 1}, 2, 42)
        self.assertEqual(model.estimator.named_steps['svm'].C, 10.)
        self.assertNotEqual(model.estimator.named_steps['scale'], 'passthrough')
        x = np.random.default_rng(4).normal(size=(12, 2))
        y = np.arange(12) % 2
        model.fit(x, y)  # Original full-fitting indices would exceed this subset.
        np.testing.assert_allclose(model.predict_proba(x).sum(1), 1.)
        self.assertEqual(saved.cv[0][1].max(), 23)
        with self.assertRaisesRegex(ValueError, 'metadata'):
            local_calibrated_clone(bundle, ['b', 'a'], {'test': 1}, 2, 42)

    def test_category_experts_receive_more_weight_with_shrinkage_for_sparse_evidence(self):
        targets = np.array([0, 0, 1, 1])
        oof = np.array([np.eye(2)[[0, 0, 0, 1]], np.eye(2)[[0, 1, 1, 1]]])
        weights, _ = learn_weights(oof, targets, prior_strength=2, power=4)
        self.assertEqual(weights.argmax(0).tolist(), [0, 1])
        np.testing.assert_allclose(weights.sum(0), 1.)
        strongly_smoothed, _ = learn_weights(oof, targets, prior_strength=1e6, power=4)
        np.testing.assert_allclose(strongly_smoothed, .5, atol=1e-5)

    def test_weighted_scores_apply_every_category_without_true_labels(self):
        arrays = np.array([[[.8, .2]], [[.1, .9]]])
        weights = np.array([[.9, .4], [.1, .6]])
        predicted = weighted_probabilities(arrays, weights)
        expected = np.array([[.73, .62]])
        expected /= expected.sum(1, keepdims=True)
        np.testing.assert_allclose(predicted, expected)
        with self.assertRaises(ValueError):
            weighted_probabilities(arrays, weights[:, :1])
        with self.assertRaises(ValueError):
            weighted_probabilities(arrays, weights * 2)


if __name__ == '__main__':
    unittest.main()
