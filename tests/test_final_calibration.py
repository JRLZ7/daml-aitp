import unittest

import numpy as np
from scipy.special import softmax

from src.final_calibration import fit_temperature


class TemperatureTests(unittest.TestCase):
    def test_overconfident_errors_soften_without_changing_class_order(self):
        logits = np.array([[8., 0.], [0., 8.], [8., 0.], [8., 0.]])
        targets = np.array([0, 1, 1, 0])
        result = fit_temperature(logits, targets)
        self.assertGreater(result['temperature'], 1.)
        self.assertLess(result['oof_nll_after'], result['oof_nll_before'])
        np.testing.assert_array_equal(softmax(logits / result['temperature'], axis=1).argmax(1),
                                      logits.argmax(1))
        self.assertEqual(result['scope'], 'fitting_only_oof')

    def test_nonfinite_and_out_of_range_targets_rejected(self):
        for logits, targets in [(np.array([[np.nan, 1.]]), [0]),
                                (np.array([[1., 2.]]), [2])]:
            with self.assertRaises(ValueError):
                fit_temperature(logits, targets)


if __name__ == '__main__':
    unittest.main()
