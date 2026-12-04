from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from src.common import sha256, write_json
from src.embedding_lda import verified_fresh_features
from src.fusion import normalized_features


class EmbeddingLdaTests(unittest.TestCase):
    def test_fresh_feature_reuse_checks_origin_hashes_sources_and_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, origin, cache_path, proof_path = [root/name for name in ['encoder.pt', 'origin.joblib', 'fresh.pt', 'proof.json']]
            source.write_bytes(b'synthetic encoder')
            origin.write_bytes(b'synthetic origin identity')
            classes, metadata = ['a', 'b'], {'split': 'test-only'}
            records = pd.DataFrame({'id': ['v0', 'v1'], 'label': classes})
            values = torch.tensor([[1., 2.], [3., 1.]])
            bundle = {'classes': classes, 'split_metadata': metadata, 'component_dimensions': [2],
                      'input_sha256': {str(source): sha256(source)}, 'config': {'components': [{'checkpoint': str(source)}]}}
            cache = {'blocks': [values], 'ids': records.id.tolist(), 'targets': [0, 1], 'classes': classes,
                     'split_metadata': metadata, 'component_dimensions': [2], 'source_checkpoint_sha256': [sha256(source)]}

            def save(candidate):
                torch.save(candidate, cache_path)
                proof = {'all_validation_labels_match': True, 'all_ids_targets_classes_match': True,
                         'fresh_feature_cache_sha256': sha256(cache_path), 'bundle_sha256': sha256(origin)}
                write_json(proof_path, proof)

            save(cache)
            actual = verified_fresh_features(bundle, records, cache_path, proof_path, origin)
            np.testing.assert_allclose(actual, normalized_features([values]).double().numpy())
            for key, invalid in [('ids', ['v1', 'v0']), ('targets', [1, 0]), ('classes', ['b', 'a']),
                                 ('component_dimensions', [3]), ('source_checkpoint_sha256', ['wrong'])]:
                save({**cache, key: invalid})
                with self.assertRaisesRegex(ValueError, key):
                    verified_fresh_features(bundle, records, cache_path, proof_path, origin)
            save(cache)
            origin.write_bytes(b'changed origin')
            with self.assertRaisesRegex(ValueError, 'hash differs'):
                verified_fresh_features(bundle, records, cache_path, proof_path, origin)
            save(cache)
            cache_path.write_bytes(b'tampered features')
            with self.assertRaisesRegex(ValueError, 'hash differs'):
                verified_fresh_features(bundle, records, cache_path, proof_path, origin)
