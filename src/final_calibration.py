"""Fitting-only OOF V2 temperature and one fixed S010 blend."""

import argparse
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.model_selection import StratifiedKFold
import torch

from .common import ROOT, sha256, write_json
from .confirm_views import fixed_head
from .dataset import load_training_records
from .evaluate import save_validation
from .final_v2_blend import aligned_scores
from .finetune import reserve_run, result_row, snapshot_sources
from .models import load_checkpoint
from .regularization import check_cached_batch, paired_comparison
from .train import append_result


def fit_temperature(logits, targets):
    values = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=int)
    if (values.ndim != 2 or len(values) != len(targets) or not np.isfinite(values).all() or
            (targets < 0).any() or (targets >= values.shape[1]).any()):
        raise ValueError('Invalid fitting OOF logits or targets')
    def nll(log_t):
        scaled = values / math.exp(log_t)
        return float((logsumexp(scaled, axis=1) - scaled[np.arange(len(targets)), targets]).mean())
    result = minimize_scalar(nll, bounds=(math.log(.25), math.log(4)), method='bounded',
                             options={'xatol': 1e-5})
    if not result.success:
        raise ValueError('Temperature optimization failed')
    return {'temperature': math.exp(float(result.x)), 'oof_nll_before': nll(0),
            'oof_nll_after': float(result.fun), 'scope': 'fitting_only_oof', 'bounds': [.25, 4.]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--s010-validation', type=Path, required=True)
    parser.add_argument('--owner', required=True)
    args = parser.parse_args()
    run_id = 'E101-jz-v2-temperature-v1'
    source = ROOT / 'outputs/E021-convnextv2-frozen-v1'
    expected = 'b0884764da64382568404e178c1118c9f0d5c8e8c5e4e03b8da886bad2e7204a'
    if sha256(source / 'best.pt') != expected or not args.s010_validation.is_file():
        raise ValueError('Missing/mismatched source inputs')
    output, provenance = reserve_run(run_id)
    row = result_row(run_id, args.owner, provenance, 'oof_temperature_fixed_blend', 'E021+E062', 'D-E101-JZ')
    row.update(reference_run='E062-maxvit-xl-uncertainty-v1')
    started = time.perf_counter()
    try:
        torch.set_num_threads(4)
        snapshot_sources(output)
        fit, val, classes, metadata = load_training_records(ROOT / 'data/raw', ROOT / 'splits')
        model, _, parent = load_checkpoint(source / 'best.pt', torch.device('cpu'))
        cache = torch.load(source / 'features.pt', weights_only=True, map_location='cpu')
        if cache['classes'] != classes or cache['split_metadata'] != metadata or parent['split_metadata'] != metadata:
            raise ValueError('Cache classes or split mismatch')
        for key, records in [('train', fit), ('validation', val)]:
            check_cached_batch(cache['batches'][key], records, classes)
        x, y, ids = cache['batches']['train']
        folds = list(StratifiedKFold(3, shuffle=True, random_state=42).split(x, y))
        oof = np.full((len(x), len(classes)), np.nan)
        seen = np.zeros(len(x), dtype=int)
        config = json.loads((source / 'config.json').read_text())['training'] | {'seed': 42}
        epochs = parent['best_epoch']
        partition = []
        for index, (training, heldout) in enumerate(folds):
            assert not set(training) & set(heldout)
            head = torch.nn.Linear(x.shape[1], len(classes))
            fixed_head(head, x[training].unsqueeze(0), y[training], epochs, False, config)
            with torch.inference_mode():
                oof[heldout] = head(x[heldout]).numpy()
            seen[heldout] += 1
            torch.save(head.state_dict(), output / f'fold_{index}_head.pt')
            partition.append({'fold': index, 'fitting_ids': [ids[i] for i in training],
                              'heldout_ids': [ids[i] for i in heldout]})
        if not (seen == 1).all():
            raise ValueError('OOF coverage differs')
        calibration = fit_temperature(oof, y.numpy())
        # Persist the fitted choice before reading/scoring validation probabilities.
        write_json(output / 'temperature.json', calibration)
        write_json(output / 'fitting_folds.json', partition)
        np.savez(output / 'fitting_oof.npz', logits=oof, targets=y.numpy(), ids=np.array(ids))
        write_json(output / 'config.json', {'source_checkpoint_sha256': expected,
                   'source_features_sha256': sha256(source / 'features.pt'), 'epochs_locked': epochs,
                   's010_validation_sha256': sha256(args.s010_validation), 'weight': .2,
                   'head_training': config, 'calibration': calibration, 'split_metadata': metadata})
        original, s010 = aligned_scores(args.s010_validation, val, classes)
        targets = cache['batches']['validation'][1].numpy()
        with torch.inference_mode():
            logits = model.head(cache['batches']['validation'][0]).numpy().astype(np.float64)
        probabilities = softmax(logits / calibration['temperature'], axis=1)
        if int((s010.argmax(1) == targets).sum()) != 982 or int((logits.argmax(1) == targets).sum()) != 964:
            raise ValueError('Expected development source scores differ')
        scores = .8 * s010 + .2 * probabilities
        metrics = save_validation(output, val.id.tolist(), targets, scores, classes)
        metrics.update(calibration=calibration, gate_met=metrics['correct'] >= 985,
                       paired_vs_s010=paired_comparison(original, pd.read_csv(output / 'val_predictions.csv')),
                       calibration_fit_excludes_main_validation=True, test_inference_performed=False)
        np.savez(output / 'validation_calibrated.npz', probabilities=probabilities,
                 ids=np.array(val.id), classes=np.array(classes))
        write_json(output / 'metrics.json', metrics)
        row.update(status='completed', val_accuracy=metrics['val_accuracy'], val_examples=len(val))
        print(json.dumps(metrics, indent=2))
    except Exception:
        (output / 'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        row['train_minutes'] = (time.perf_counter() - started) / 60
        append_result(row)


if __name__ == '__main__':
    main()
