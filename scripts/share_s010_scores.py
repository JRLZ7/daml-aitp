"""Package only the private scores needed for the final V2/S010 blend."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import zipfile


MEMBER_SHA256 = '4f398abe2f5318e6655ff588c110ca85ce3daf66b4ba6d4c73bbe6f48508758c'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def check_validation(path, classes):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1066 or len({r['id'] for r in rows}) != 1066:
        raise ValueError('Expected 1066 unique validation IDs')
    correct = 0
    for row in rows:
        values = [float(row['p_' + c]) for c in classes]
        if any(not math.isfinite(p) or p < 0 for p in values) or abs(sum(values) - 1) > 1e-5:
            raise ValueError('Invalid probability distribution')
        if classes[max(range(len(classes)), key=values.__getitem__)] != row['pred_label']:
            raise ValueError('Probability winner and saved label differ')
        correct += row['pred_label'] == row['true_label']
    if correct != 982:
        raise ValueError('Expected E062 development predictions: 982/1066 correct')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument('--repo', type=Path, default=root)
    parser.add_argument('--validation', type=Path)
    parser.add_argument('--members', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    validation = args.validation or args.repo / 'outputs/E062-maxvit-xl-uncertainty-v1/val_predictions.csv'
    members = args.members or args.repo / 'outputs/S009-maxvit-xl-seven-member-v1/member_probabilities.npz'
    output = args.output or args.repo / 'outputs/team-share/S010_scores.zip'
    class_path = next((args.repo / p for p in ['data/classes.csv', 'data/raw/classes.csv']
                       if (args.repo / p).is_file()), None)
    missing = [str(p) for p in (validation, members) if not p.is_file()]
    if missing or class_path is None:
        parser.error('Missing local assets: ' + ', '.join(missing or ['classes.csv']))
    with class_path.open(newline='', encoding='utf-8-sig') as stream:
        classes = [r['label'] for r in csv.DictReader(stream)]
    if len(classes) != 67 or len(set(classes)) != 67:
        raise ValueError('Expected 67 unique classes')
    check_validation(validation, classes)
    if digest(members) != MEMBER_SHA256:
        raise ValueError('S009 member archive differs from its recorded checksum')
    if output.exists():
        parser.error('Output exists; choose a new path')
    manifest = {'schema': 1, 'classes': classes, 'validation_correct': 982,
                'files': {'E062_val_predictions.csv': digest(validation),
                          'S009_member_probabilities.npz': digest(members)},
                'scope': 'Private team probability transfer only; no images, weights, credentials or test labels'}
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        archive.write(validation, 'E062_val_predictions.csv')
        archive.write(members, 'S009_member_probabilities.npz')
        archive.writestr('manifest.json', json.dumps(manifest, indent=2))
    print(f'Saved {output}\nSHA256: {digest(output)}\nShare this ZIP privately with your teammate; nothing uploaded.')


if __name__ == '__main__':
    main()
