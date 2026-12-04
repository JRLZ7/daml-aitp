import unittest

import numpy as np

from src.voting import vote


class VotingTests(unittest.TestCase):
    def test_majority_can_differ_from_probability_mean_and_ties_use_probabilities(self):
        arrays = np.array([[[.51, .49, 0], [.5, .2, .3]],
                           [[.51, .49, 0], [.1, .5, .4]],
                           [[.01, .99, 0], [.1, .1, .8]]])
        soft, hard, counts = vote(arrays)
        self.assertEqual(soft.argmax(1).tolist(), [1, 2])
        self.assertEqual(hard.tolist(), [0, 2])
        self.assertEqual(counts.tolist(), [[2, 1, 0], [1, 1, 1]])
        np.testing.assert_allclose(soft.sum(1), 1.)

    def test_final_tie_uses_fixed_class_order_and_invalid_scores_rejected(self):
        _, hard, _ = vote([[[.8, .2]], [[.2, .8]]])
        self.assertEqual(hard.tolist(), [0])
        with self.assertRaises(ValueError):
            vote([[[.8, .8]], [[.2, .8]]])
        with self.assertRaises(ValueError):
            vote([[[np.nan, .2]], [[.2, .8]]])


if __name__ == '__main__':
    unittest.main()
