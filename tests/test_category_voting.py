import unittest

import numpy as np

from src.category_voting import learn_weights, weighted_probabilities


class CategoryVotingTests(unittest.TestCase):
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
