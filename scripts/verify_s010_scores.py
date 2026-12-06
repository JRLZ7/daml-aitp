"""Reconstruct S010 labels from the pinned member archive without image inference."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from share_s010_scores import MEMBER_SHA256, digest


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--members', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=root / 'outputs/S010-score-reconstruction-v1')
    args = parser.parse_args()
    if digest(args.members) != MEMBER_SHA256:
        raise ValueError('Member archive does not match the pinned S009 checksum')
    classes = pd.read_csv(args.data_dir / 'classes.csv').label.tolist()
    test = pd.read_csv(args.data_dir / 'test.csv', dtype=str)
    sample = pd.read_csv(args.data_dir / 'sample_submission.csv', dtype=str)
    if (len(classes) != 67 or len(set(classes)) != 67 or len(test) != 1340 or
            not test.id.is_unique or not sample.id.is_unique or set(test.id) != set(sample.id)):
        raise ValueError('Unexpected class or sample/test ID contract')
    with np.load(args.members, allow_pickle=False) as archive:
        probabilities = archive['probabilities']
        ids = archive['ids'].tolist()
        if archive['classes'].tolist() != classes or ids != test.id.tolist():
            raise ValueError('Archive class or ID order differs')
    if (probabilities.shape != (7, 1340, 67) or not np.isfinite(probabilities).all() or
            (probabilities < 0).any() or
            not np.allclose(probabilities.sum(axis=2), 1, atol=1e-5, rtol=0)):
        raise ValueError('Invalid member distributions')
    six = probabilities[:6].mean(axis=0)
    ordered = np.sort(six, axis=1)
    active = ordered[:, -1] - ordered[:, -2] <= .2
    scores = probabilities.mean(axis=0)
    scores[active] = .8 * six[active] + .2 * probabilities[6, active]
    labels = pd.Series(np.asarray(classes)[scores.argmax(1)], index=ids)
    result = pd.DataFrame({'id': sample.id, 'label': sample.id.map(labels)})
    original = root / 'submissions/final/E047_MaxViT_XL_uncertainty_S010.csv'
    pd.testing.assert_frame_equal(result, pd.read_csv(original, dtype=str))
    lf_bytes = result.to_csv(index=False, lineterminator='\n').encode()
    crlf_bytes = result.to_csv(index=False, lineterminator='\r\n').encode()
    expected = json.loads((root / 'experiments/metrics/S010-maxvit-xl-uncertainty-v1/verification.json').read_text())['csv_sha256']
    if hashlib.sha256(crlf_bytes).hexdigest() != expected:
        raise ValueError('Reconstructed Windows CSV differs from recorded S010 bytes')
    if original.read_bytes() not in (lf_bytes, crlf_bytes):
        raise ValueError('Working CSV differs by more than line endings')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / 'S010_reconstructed_exact.csv').write_bytes(crlf_bytes)
    verification = {'rows': 1340, 'all_labels_match': True, 'sample_ids_and_class_order_match': True,
                    'member_archive_sha256': MEMBER_SHA256, 'increased_weight_rows': int(active.sum()),
                    'recorded_windows_csv_sha256': expected, 'working_csv_sha256': digest(original),
                    'lf_csv_sha256': hashlib.sha256(lf_bytes).hexdigest(),
                    'crlf_csv_sha256': hashlib.sha256(crlf_bytes).hexdigest(),
                    'line_endings_only_difference': True, 'fresh_image_inference_performed': False,
                    'test_accuracy_independently_verified': False, 'uploaded': False}
    (args.output_dir / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n')
    print(json.dumps(verification, indent=2))


if __name__ == '__main__':
    main()
