import unittest
import tempfile
from pathlib import Path
import json

import numpy as np

from src.category_voting import learn_weights, weighted_probabilities, local_calibrated_clone


class CategoryVotingTests(unittest.TestCase):
    def test_reused_classifier_output_requires_unchanged_checkpoint_and_csv(self):
        import joblib
        import pandas as pd
        from src.common import sha256, write_json
        from src.category_voting import reused_verified_members
        from src.evaluate import save_validation
        from src.classifier_screen import build_classifier
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fresh = root/'full-image-recheck'
            fresh.mkdir()
            x = np.random.default_rng(4).normal(size=(20, 2)); y = np.arange(20) % 2
            model = build_classifier('linear_svm'); model.fit(x, y)
            checkpoint = root/'best_bundle.joblib'
            joblib.dump({'classifier': model}, checkpoint)
            digest = sha256(checkpoint)
            values = model.predict_proba(x[:4])
            records = pd.DataFrame({'id': ['a','b','c','d'], 'label': ['a','b','a','b']})
            save_validation(fresh, records.id.tolist(), y[:4], values, ['a','b'])
            write_json(root/'metrics.json', {'bundle_sha256': digest})
            write_json(fresh/'verification.json', {'all_validation_labels_match': True, 'all_ids_targets_classes_match': True,
                'bundle_sha256': digest, 'fresh_predictions_sha256': sha256(fresh/'val_predictions.csv')})
            manifest = {'members': [{'checkpoint': str(checkpoint), 'checkpoint_sha256': digest}]}
            actual, inputs = reused_verified_members([root], manifest, records, ['a','b'], {})
            np.testing.assert_allclose(actual[0], values, rtol=0, atol=1e-15)
            self.assertIn(str(checkpoint), inputs)
            with (fresh/'val_predictions.csv').open('a') as stream: stream.write('\n')
            with self.assertRaisesRegex(ValueError, 'verification differs'):
                reused_verified_members([root], manifest, records, ['a','b'], {})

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
