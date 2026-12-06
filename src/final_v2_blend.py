"""Fixed final V2/S010 comparison, with strict prediction alignment."""

import argparse
import json
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd

from .common import ROOT, sha256, write_json
from .dataset import load_training_records
from .evaluate import save_validation
from .final_refit import check_probabilities
from .finetune import reserve_run, result_row, snapshot_sources
from .regularization import paired_comparison
from .train import append_result


WEIGHTS = (.2, .5)


def aligned_scores(path, records, classes):
    frame = pd.read_csv(path, dtype={'id': str})
    if not frame.id.is_unique or set(frame.id) != set(records.id):
        raise ValueError('Prediction IDs differ from the exact shared validation set')
    frame = frame.set_index('id').loc[records.id].reset_index()
    if frame.true_label.tolist() != records.label.tolist():
        raise ValueError('Validation labels differ from the provided training manifest')
    values = check_probabilities(frame[['p_' + c for c in classes]].to_numpy(), len(records), len(classes))
    if np.asarray(classes)[values.argmax(1)].tolist() != frame.pred_label.tolist():
        raise ValueError('Probability/class order disagrees with saved labels')
    return frame, values


def blend(s010, v2, weight):
    if not 0 <= weight <= 1 or s010.shape != v2.shape:
        raise ValueError('Invalid blend weight or shape')
    return (1 - weight) * s010 + weight * v2


def evaluate(args):
    for path in [args.s010_validation, args.v2_validation]:
        if not path.is_file():
            raise FileNotFoundError(f'Missing actual probability file: {path}')
    _, val, classes, metadata = load_training_records(args.data_dir, ROOT / 'splits')
    original, s010 = aligned_scores(args.s010_validation, val, classes)
    v2_frame, v2 = aligned_scores(args.v2_validation, val, classes)
    targets = np.array([classes.index(label) for label in val.label])
    if (int((s010.argmax(1) == targets).sum()) != 982 or
            int((v2.argmax(1) == targets).sum()) != 964):
        raise ValueError('Expected E062982 and E021964 development predictions; never use full-data checkpoints here')
    output, provenance = reserve_run(args.run_id)
    row = result_row(args.run_id, args.owner, provenance, 'fixed_probability_blend', 'E062+E021', 'D-E100-JZ')
    row.update(reference_run='E062-maxvit-xl-uncertainty-v1')
    started = time.perf_counter()
    try:
        snapshot_sources(output)
        write_json(output / 'config.json', {'weights': list(WEIGHTS), 'minimum_net_correct': 3,
                   'source_hashes': {str(p): sha256(p) for p in [args.s010_validation, args.v2_validation]},
                   'split_metadata': metadata, 'classes': classes})
        runs = []
        for weight in WEIGHTS:
            directory = output / f'v2_{weight:g}'
            directory.mkdir()
            scores = blend(s010, v2, weight)
            metrics = save_validation(directory, val.id.tolist(), targets, scores, classes)
            current = pd.read_csv(directory / 'val_predictions.csv', dtype={'id': str})
            metrics.update(v2_weight=weight, paired_vs_s010=paired_comparison(original, current))
            write_json(directory / 'metrics.json', metrics)
            runs.append(metrics)
        best = min(runs, key=lambda r: (-r['correct'], r['v2_weight']))
        summary = {'runs': runs, 'selected_weight': best['v2_weight'], 'correct': best['correct'],
                   'gate_met': best['correct'] >= 985,
                   'not_an_independent_test_estimate': True, 'test_inference_performed': False}
        write_json(output / 'summary.json', summary)
        row.update(status='completed', val_accuracy=best['val_accuracy'], val_examples=len(val))
        print(json.dumps(summary, indent=2))
    except Exception:
        (output / 'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        row['train_minutes'] = (time.perf_counter() - started) / 60
        append_result(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--s010-validation', type=Path, required=True)
    parser.add_argument('--v2-validation', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--run-id', default='E100-jz-s010-v2-blend-v1')
    parser.add_argument('--owner', required=True)
    evaluate(parser.parse_args())


if __name__ == '__main__':
    main()
