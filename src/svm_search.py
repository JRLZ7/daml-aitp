"""Select linear-SVM settings using fitting-only CV, then evaluate validation once."""

import argparse
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits
import torch

from .classifier_screen import probabilities
from .common import ROOT, load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .evaluate import save_validation
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import load_component, normalized_features
from .regularization import paired_comparison
from .train import append_result


def estimator(settings, seed=42):
    scaling = ('passthrough' if settings['scaling'] == 'none' else
               Pipeline([('standardize', StandardScaler()), ('normalize', Normalizer())]))
    if settings['scaling'] not in ('none', 'standardize_l2'):
        raise ValueError('Unknown SVM scaling policy')
    return Pipeline([('scale', scaling),
                     ('svm', LinearSVC(C=settings['C'], class_weight=settings['class_weight'],
                                       dual='auto', random_state=seed, max_iter=20000, tol=1e-4))])


def search(values, targets, folds, candidates, seed=42, progress=None):
    """No main-validation inputs are accepted by this search."""
    rows = []
    for index, settings in enumerate(candidates):
        fold_scores, messages = [], []
        correct, total, converged = 0, 0, True
        for fitting, heldout in folds:
            model = estimator(settings, seed)
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter('always')
                model.fit(values[fitting], targets[fitting])
            messages.extend(str(item.message) for item in captured)
            converged &= not any(issubclass(item.category, ConvergenceWarning) for item in captured)
            predicted = model.predict(values[heldout])
            hits = int((predicted == targets[heldout]).sum())
            correct += hits
            total += len(heldout)
            fold_scores.append(hits / len(heldout))
        row = {'candidate_index': index, **settings, 'cv_accuracy': correct / total,
               'cv_correct': correct, 'cv_examples': total, 'fold_accuracies': fold_scores,
               'converged': bool(converged), 'warnings': messages}
        rows.append(row)
        if progress:
            progress(rows)
    eligible = [row for row in rows if row['converged']]
    if not eligible:
        raise ValueError('No SVM candidate converged in every fitting fold')
    winner = min(eligible, key=lambda row: (-row['cv_accuracy'], row['C'],
                                          row['scaling'] != 'none', row['class_weight'] is not None))
    return winner, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--owner', required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    specs = config.get('components') or [config['component']]
    output, provenance = reserve_run(args.run_id)
    row = result_row(args.run_id, args.owner, provenance,
                     'multifeature_linear_svm_search' if len(specs) > 1 else 'linear_svm_search',
                     ';'.join(spec['checkpoint'] for spec in specs), config.get('decision_id', 'D-E024'))
    row.update(reference_run=config.get('reference_run', 'E020-classifier-screen-v1-linear_svm'),
               hypothesis='Fitting-only CV selects better SVM regularization, scaling and class weights')
    started = time.perf_counter()
    try:
        snapshot_sources(output)
        write_json(output / 'config.json', config)
        (output / 'environment.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
        torch.set_num_threads(config['cpu_threads'])
        fit, val, classes, metadata = load_training_records(
            repo_path(config['data']['directory']), repo_path(config['data']['split_directory']))
        encoders, fitting_blocks, validation_blocks, hashes = [], [], [], {}
        for spec in specs:
            encoder, blocks, sources = load_component(spec, fit, val, classes, metadata)
            encoders.append(encoder)
            fitting_blocks.append(blocks[0])
            validation_blocks.append(blocks[1])
            hashes.update(sources)
        x_fit = normalized_features(fitting_blocks).double().numpy()
        y_fit = np.asarray([classes.index(label) for label in fit['label']])
        splitter = StratifiedKFold(n_splits=config['folds'], shuffle=True, random_state=config['seed'])
        folds = list(splitter.split(x_fit, y_fit))
        partition = []
        for index, (training, heldout) in enumerate(folds):
            training_ids, heldout_ids = fit['id'].iloc[training].tolist(), fit['id'].iloc[heldout].tolist()
            if set(training_ids) & set(heldout_ids) or (set(training_ids) | set(heldout_ids)) & set(val['id']):
                raise ValueError('SVM CV partition leakage')
            partition.append({'fold': index, 'fitting_ids': training_ids, 'heldout_ids': heldout_ids})
        write_json(output / 'fitting_cv_folds.json', partition)
        write_json(output / 'input_sha256.json', hashes)
        candidates = [{'C': c, 'scaling': scaling, 'class_weight': weight}
                      for c, scaling, weight in product(config['C_values'], config['scaling'], config['class_weights'])]

        def progress(rows):
            write_json(output / 'cv_results.json', rows)
            pd.DataFrame(rows).to_csv(output / 'cv_results.csv', index=False)
            print(f'CV {len(rows)}/{len(candidates)}: {rows[-1]}', flush=True)

        with threadpool_limits(limits=config['cpu_threads']):
            winner, rows = search(x_fit, y_fit, folds, candidates, config['seed'], progress)
            settings = {key: winner[key] for key in ('C', 'scaling', 'class_weight')}
            # Persist the fitting-only choice before inspecting main validation scores.
            write_json(output / 'selection.json', {'selection_scope': 'fitting_only_cv', **winner})
            model = CalibratedClassifierCV(estimator(settings, config['seed']), method='sigmoid',
                                           cv=folds, ensemble=False, n_jobs=1)
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter('always')
                model.fit(x_fit, y_fit)
            if any(issubclass(item.category, ConvergenceWarning) for item in captured):
                raise ValueError('Selected calibrated SVM did not converge')
            x_val = normalized_features(validation_blocks).double().numpy()
            y_val = np.asarray([classes.index(label) for label in val['label']])
            predicted = probabilities(model, x_val, len(classes))
            train_accuracy = float(model.score(x_fit, y_fit))
            bundle = {'classifier': model, 'classes': classes, 'split_metadata': metadata,
                      'normalization': 'per_image_per_component_l2' if len(specs) > 1 else 'per_image_l2',
                      'feature_dimensions': x_fit.shape[1], 'input_sha256': hashes,
                      'config': config, 'provenance': provenance}
            if len(specs) > 1:
                bundle.update(encoder_checkpoints=encoders,
                              component_dimensions=[block.shape[1] for block in fitting_blocks])
            else:
                bundle['encoder_checkpoint'] = encoders[0]
            joblib.dump(bundle, output / 'best_bundle.joblib', compress=0)
            restored = joblib.load(output / 'best_bundle.joblib')
            reloaded = probabilities(restored['classifier'], x_val, len(classes))
            np.testing.assert_allclose(reloaded, predicted, atol=1e-12, rtol=0)
        metrics = save_validation(output, val['id'].tolist(), y_val, predicted, classes)
        reference = pd.read_csv(ROOT / config['reference_predictions'], dtype={'id': str})
        current = pd.read_csv(output / 'val_predictions.csv', dtype={'id': str})
        metrics.update(selected_settings=settings, fitting_cv_accuracy=winner['cv_accuracy'],
                       selection_scope='fitting_only_cv', candidate_count=len(rows),
                       train_accuracy=train_accuracy, warnings=[str(item.message) for item in captured],
                       bundle_sha256=sha256(output / 'best_bundle.joblib'),
                       round_trip_max_probability_difference=float(np.abs(reloaded - predicted).max()),
                       paired_vs_reference=paired_comparison(reference, current))
        if row['reference_run'] == 'E020-classifier-screen-v1-linear_svm':
            metrics['paired_vs_E020'] = metrics['paired_vs_reference']
        write_json(output / 'metrics.json', metrics)
        row.update(status='completed', val_accuracy=metrics['val_accuracy'], val_examples=len(val))
        print(metrics, flush=True)
    except Exception:
        (output / 'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        row['train_minutes'] = (time.perf_counter() - started) / 60
        append_result(row)


if __name__ == '__main__':
    main()
