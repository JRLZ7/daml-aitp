import unittest
from pathlib import Path
import tempfile

import numpy as np
from scipy.special import softmax

from src.probability_calibration import fit_calibration, nll, temperature_probabilities
from src.common import write_json
from src.temperature_voting import validate_folds


class ProbabilityCalibrationTests(unittest.TestCase):
    def test_fitting_fold_guard_rejects_heldout_overlap_and_duplicate_coverage(self):
        fitting = [f'f{i}' for i in range(9)]
        folds = [{'fitting_ids': [value for index, value in enumerate(fitting) if index % 3 != fold],
                  'heldout_ids': [value for index, value in enumerate(fitting) if index % 3 == fold]} for fold in range(3)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'folds.json'
            write_json(path, folds)
            validate_folds(path, fitting, ['validation-only'])
            invalid = [dict(fold) for fold in folds]
            invalid[0] = {**invalid[0], 'heldout_ids': invalid[0]['heldout_ids']+['validation-only']}
            write_json(path, invalid)
            with self.assertRaises(ValueError):
                validate_folds(path, fitting, ['validation-only'])
            write_json(path, [folds[0], folds[0], folds[2]])
            with self.assertRaises(ValueError):
                validate_folds(path, fitting, ['validation-only'])

    def test_small_fitting_calibration_reduces_nll_preserves_argmax_and_bounds(self):
        rng = np.random.default_rng(42)
        targets = rng.integers(0, 3, 360)
        logits = rng.normal(size=(2, 360, 3))
        logits[:, np.arange(360), targets] += 2.
        values = np.asarray([softmax(logits[0]*5., axis=1), softmax(logits[1]*.3, axis=1)])
        weights = np.array([[.6, .4, .5], [.4, .6, .5]])
        fitted = fit_calibration(values, targets, weights)
        temperatures = np.asarray(fitted['temperatures'])
        self.assertTrue(((temperatures >= .25) & (temperatures <= 4.)).all())
        self.assertGreater(temperatures[0], 1.)
        self.assertLess(temperatures[1], 1.)
        calibrated = temperature_probabilities(values, temperatures)
        np.testing.assert_array_equal(calibrated.argmax(2), values.argmax(2))
        for index in range(2):
            self.assertLessEqual(nll(calibrated[index], targets), nll(values[index], targets)+1e-8)
        for matrix in fitted['variants'].values():
            np.testing.assert_allclose(np.sum(matrix, axis=0), 1., rtol=0, atol=1e-12)
            self.assertTrue((np.asarray(matrix) > 0).all())
        self.assertTrue(fitted['global_optimizer']['success'])

    def test_identity_temperature_and_invalid_inputs(self):
        values = np.array([[[.2, .8], [.7, .3]]])
        np.testing.assert_allclose(temperature_probabilities(values, [1.]), values, rtol=0, atol=1e-15)
        for temperatures in [[0.], [np.nan], [1., 2.]]:
            with self.assertRaises(ValueError):
                temperature_probabilities(values, temperatures)
