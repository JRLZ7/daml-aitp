"""Equal-weight validation probability ensemble; never infer probabilities from confidence."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .common import repo_path, sha256, write_json
from .dataset import load_training_records
from .evaluate import save_validation
from .train import append_result


def load_prediction_arrays(paths, validation, classes):
    ids = validation['id'].tolist()
    labels = validation['label'].tolist()
    columns = ['p_' + label for label in classes]
    arrays = []
    if not paths:
        raise ValueError('Supply at least one probability CSV')
    for path in paths:
        frame = pd.read_csv(path, dtype={'id': str})
        if not {'id', 'true_label', *columns} <= set(frame.columns):
            raise ValueError(f'{path}: full class probabilities are required; compact labels/confidence are insufficient')
        if frame['id'].isna().any() or not frame['id'].is_unique or set(frame['id']) != set(ids):
            raise ValueError(f'{path}: validation IDs differ from the shared split')
        if set(c for c in frame if c.startswith('p_')) != set(columns):
            raise ValueError(f'{path}: probability classes differ')
        frame = frame.set_index('id').loc[ids]
        if frame['true_label'].tolist() != labels:
            raise ValueError(f'{path}: validation labels differ')
        probabilities = frame[columns].to_numpy(dtype=np.float64)
        if (not np.isfinite(probabilities).all() or (probabilities < 0).any() or
                (probabilities > 1).any() or
                not np.allclose(probabilities.sum(1), 1., rtol=0, atol=1e-5)):
            raise ValueError(f'{path}: invalid probability distributions')
        arrays.append(probabilities)
    targets = np.asarray([classes.index(label) for label in labels])
    return ids, targets, arrays


def average_predictions(paths, validation, classes):
    if len(paths) < 2:
        raise ValueError('Supply at least two probability CSVs')
    ids, targets, arrays = load_prediction_arrays(paths, validation, classes)
    averaged = np.mean(arrays, axis=0)
    baseline = arrays[0].argmax(1) == targets
    ensemble = averaged.argmax(1) == targets
    comparison = {
        'reference_correct': int(baseline.sum()),
        'corrected': int((~baseline & ensemble).sum()),
        'regressed': int((baseline & ~ensemble).sum()),
        'log_loss': float(-np.log(np.clip(averaged[np.arange(len(targets)), targets], 1e-15, 1)).mean()),
        'members': [{'path': str(path), 'sha256': sha256(path),
                     'correct': int((array.argmax(1) == targets).sum())}
                    for path, array in zip(paths, arrays)],
    }
    return ids, targets, averaged, comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', nargs='+', type=Path, required=True,
                        help='Full validation CSVs; first member is the paired reference')
    parser.add_argument('--data-dir', type=Path, default=repo_path('data/raw'))
    parser.add_argument('--split-dir', type=Path, default=repo_path('splits'))
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--owner', required=True)
    args = parser.parse_args()
    from .finetune import reserve_run, result_row, snapshot_sources
    output, provenance = reserve_run(args.run_id)
    members = [path.parent.name for path in args.predictions]
    row = result_row(args.run_id, args.owner, provenance, 'probability_ensemble',
                     ';'.join(members), 'D-E014')
    row['reference_run'] = members[0]
    started = time.perf_counter()
    write_json(output / 'config.json', {'predictions': [str(p) for p in args.predictions],
                                      'weights': 'equal', 'data_dir': str(args.data_dir),
                                      'split_dir': str(args.split_dir)})
    try:
        snapshot_sources(output)
        _, val, classes, metadata = load_training_records(args.data_dir, args.split_dir)
        ids, targets, probabilities, comparison = average_predictions(args.predictions, val, classes)
        metrics = save_validation(output, ids, targets, probabilities, classes)
        write_json(output / 'class_order.json', classes)
        write_json(output / 'split_metadata.json', metadata)
        write_json(output / 'comparison.json', comparison)
        write_json(output / 'metrics.json', {**metrics, **comparison})
        row.update(status='completed', val_accuracy=metrics['val_accuracy'],
                   val_examples=metrics['val_examples'])
        print({**metrics, **comparison})
    except Exception:
        import traceback
        (output / 'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        row['train_minutes'] = (time.perf_counter() - started) / 60
        append_result(row)


if __name__ == '__main__':
    main()
