"""Regularized discriminant/discriminative stackers on out-of-fold predictions."""

import argparse
import json
from pathlib import Path
import time
import traceback
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .classifier_screen import probabilities
from .common import ROOT, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .finetune import reserve_run, result_row, snapshot_sources
from .regularization import paired_comparison
from .train import append_result


def prediction_features(arrays, drop_last=True):
    values = np.asarray(arrays, dtype=np.float64)
    if (values.ndim != 3 or values.shape[0] < 2 or values.shape[2] < 2 or
            not np.isfinite(values).all() or (values < 0).any() or (values > 1).any() or
            not np.allclose(values.sum(2), 1., atol=1e-5, rtol=0)):
        raise ValueError('Invalid probability features')
    return np.concatenate([array[:, :-1] if drop_last else array for array in values], axis=1)


def estimator(name):
    if name == 'lda':
        return Pipeline([('scale', StandardScaler()),
                         ('discriminant', LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'))])
    if name == 'qda':
        return Pipeline([('scale', StandardScaler()), ('pca', PCA(n_components=20, svd_solver='full')),
                         ('discriminant', QuadraticDiscriminantAnalysis(reg_param=.5))])
    if name == 'logistic':
        return Pipeline([('scale', StandardScaler()),
                         ('discriminant', LogisticRegression(C=.1, solver='lbfgs',
                                                             max_iter=2000, tol=1e-4, random_state=42))])
    if name == 'hist_gradient_boost':
        return HistGradientBoostingClassifier(learning_rate=.05, max_iter=60, max_leaf_nodes=7,
                                              max_depth=3, min_samples_leaf=20, l2_regularization=2.,
                                              max_bins=63, early_stopping=False, random_state=42)
    raise ValueError('Unknown discriminant model')


def train(args):
    output, provenance = reserve_run(args.run_id)
    snapshot_sources(output)
    started = time.perf_counter()
    try:
        manifest_path = args.oof_directory / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        config = manifest['config']
        fit, validation, classes, metadata = load_training_records(ROOT / config['data_directory'],
                                                                  ROOT / config['split_directory'])
        if classes != manifest['classes'] or metadata != manifest['split_metadata']:
            raise ValueError('Discriminant source split/classes differ')
        fitting_paths = [args.oof_directory / f'{member["name"]}_fitting_oof_predictions.csv'
                         for member in manifest['members']]
        validation_paths = [ROOT / member['predictions'] for member in manifest['members']]
        fit_ids, y_fit, oof = load_prediction_arrays(fitting_paths, fit, classes)
        write_json(output / 'config.json', {'oof_directory': str(args.oof_directory), 'methods': args.methods,
                                           'feature_rules': {name: ('concatenate_member_probabilities' if name == 'hist_gradient_boost'
                                                            else 'concatenate_member_probabilities_drop_last_class') for name in args.methods},
                                           'cpu_threads': args.cpu_threads, 'selection': 'none; evaluate both fixed methods'})
        write_json(output / 'input_sha256.json', {str(path): sha256(path)
                                                 for path in [manifest_path, *fitting_paths, *validation_paths]})
        rows = []
        for name in args.methods:
            drop_last = name != 'hist_gradient_boost'
            feature_rule = ('concatenate_member_probabilities_drop_last_class' if drop_last
                            else 'concatenate_member_probabilities')
            x_fit = prediction_features(oof, drop_last=drop_last)
            folder = output / name
            folder.mkdir()
            row = result_row(f'{args.run_id}-{name}', args.owner, provenance, f'discriminant_{name}',
                             ';'.join(member['name'] for member in manifest['members']), args.decision_id)
            row.update(notes_path=f'experiments/notes/{args.run_id}.md', artifacts_path=f'outputs/{args.run_id}/{name}',
                       config_path=f'outputs/{args.run_id}/config.json',
                       hypothesis=f'{name} stacking of fitting-only OOF probabilities improves the matched ensemble',
                       reference_run='E028-category-voting-v1-equal')
            current_started = time.perf_counter()
            try:
                model = estimator(name)
                print(f'Fitting {name} on {len(fit_ids)} OOF rows / {x_fit.shape[1]} features', flush=True)
                with warnings.catch_warnings(record=True) as captured, threadpool_limits(limits=args.cpu_threads):
                    warnings.simplefilter('always')
                    model.fit(x_fit, y_fit)
                if any(issubclass(item.category, ConvergenceWarning) for item in captured):
                    raise ValueError('Stacking classifier did not converge')
                # Fit completed before validation member predictions enter the model.
                ids, targets, arrays = load_prediction_arrays(validation_paths, validation, classes)
                x_val = prediction_features(arrays, drop_last=drop_last)
                with threadpool_limits(limits=args.cpu_threads):
                    predicted = probabilities(model, x_val, len(classes))
                bundle = {'classifier': model, 'classes': classes, 'split_metadata': metadata,
                          'feature_rule': feature_rule,
                          'members': manifest['members'], 'source_manifest_sha256': sha256(manifest_path),
                          'oof_directory': str(args.oof_directory), 'method': name, 'provenance': provenance}
                joblib.dump(bundle, folder / 'bundle.joblib', compress=0)
                restored = joblib.load(folder / 'bundle.joblib')
                with threadpool_limits(limits=args.cpu_threads):
                    reloaded = probabilities(restored['classifier'], x_val, len(classes))
                np.testing.assert_allclose(predicted, reloaded, rtol=0, atol=1e-12)
                metrics = save_validation(folder, ids, targets, predicted, classes)
                reference = pd.read_csv(args.oof_directory / 'equal/val_predictions.csv', dtype={'id': str})
                current = pd.read_csv(folder / 'val_predictions.csv', dtype={'id': str})
                metrics.update(method=name, feature_dimensions=x_fit.shape[1], fitting_examples=len(fit_ids),
                               fitting_scope='OOF base predictions; no in-sample base predictions or main-validation fitting',
                               warnings=[str(item.message) for item in captured],
                               bundle_sha256=sha256(folder / 'bundle.joblib'),
                               round_trip_max_probability_difference=float(np.abs(predicted-reloaded).max()),
                               paired_vs_equal=paired_comparison(reference, current))
                write_json(folder / 'metrics.json', metrics)
                rows.append({'method': name, 'val_accuracy': metrics['val_accuracy'],
                             'correct': metrics['correct'], 'val_examples': len(validation)})
                row.update(status='completed', val_accuracy=metrics['val_accuracy'], val_examples=len(validation))
                print(metrics, flush=True)
            except Exception:
                (folder / 'failure.txt').write_text(traceback.format_exc())
                rows.append({'method': name, 'status': 'failed'})
                print(f'{name} failed; see {folder / "failure.txt"}', flush=True)
            finally:
                row['train_minutes'] = (time.perf_counter() - current_started) / 60
                append_result(row)
            pd.DataFrame(rows).to_csv(output / 'comparison.csv', index=False)
        if not any('val_accuracy' in item for item in rows):
            raise ValueError('All requested stackers failed')
    except Exception:
        (output / 'failure.txt').write_text(traceback.format_exc())
        raise


def verify(args):
    bundle = joblib.load(args.checkpoint)
    source_directory = Path(bundle['oof_directory'])
    manifest_path = source_directory / 'manifest.json'
    if sha256(manifest_path) != bundle['source_manifest_sha256']:
        raise ValueError('Discriminant source manifest changed')
    verification_path = args.member_probabilities.parent / 'verification.json'
    verification = json.loads(verification_path.read_text())
    if not verification['all_member_labels_match'] or verification['manifest_sha256'] != sha256(manifest_path):
        raise ValueError('Member probabilities lack matching full-image verification')
    if sha256(args.member_probabilities) != verification['member_probabilities_sha256']:
        raise ValueError('Verified full-image member probability file changed')
    if args.output_dir.exists():
        raise ValueError('Verification output exists')
    manifest = json.loads(manifest_path.read_text())
    _, validation, classes, metadata = load_training_records(ROOT / manifest['config']['data_directory'],
                                                            ROOT / manifest['config']['split_directory'])
    fresh = np.load(args.member_probabilities, allow_pickle=False)
    if (fresh['ids'].tolist() != validation['id'].tolist() or fresh['classes'].tolist() != classes or
            fresh['checkpoint_sha256'].tolist() != [member['checkpoint_sha256'] for member in bundle['members']] or
            classes != bundle['classes'] or metadata != bundle['split_metadata']):
        raise ValueError('Full-image feature provenance differs')
    if bundle['feature_rule'] not in ('concatenate_member_probabilities', 'concatenate_member_probabilities_drop_last_class'):
        raise ValueError('Unknown stacking feature rule')
    features = prediction_features(fresh['probabilities'], drop_last=bundle['feature_rule'].endswith('drop_last_class'))
    with threadpool_limits(limits=4):
        predicted = probabilities(bundle['classifier'], features, len(classes))
    saved = pd.read_csv(args.checkpoint.parent / 'val_predictions.csv', dtype={'id': str})
    expected = saved[['p_' + label for label in classes]].to_numpy()
    if saved['id'].tolist() != validation['id'].tolist() or not np.array_equal(predicted.argmax(1), expected.argmax(1)):
        raise ValueError('Discriminant full-image labels differ')
    np.testing.assert_allclose(predicted, expected, rtol=0, atol=1e-4)
    args.output_dir.mkdir(parents=True)
    targets = np.asarray([classes.index(label) for label in validation['label']])
    metrics = save_validation(args.output_dir, validation['id'].tolist(), targets, predicted, classes)
    write_json(args.output_dir / 'verification.json', {'all_validation_labels_match': True,
               'max_probability_difference': float(np.abs(predicted-expected).max()),
               'checkpoint_sha256': sha256(args.checkpoint), 'member_probabilities_sha256': sha256(args.member_probabilities),
               'scope': 'Reloaded meta-model on freshly reloaded full-image base-model outputs'})
    print(metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    training = commands.add_parser('train')
    training.add_argument('--oof-directory', type=Path, required=True)
    training.add_argument('--run-id', required=True)
    training.add_argument('--owner', required=True)
    training.add_argument('--cpu-threads', type=int, default=4)
    training.add_argument('--methods', nargs='+', choices=['lda', 'qda', 'logistic', 'hist_gradient_boost'], default=['lda', 'qda'])
    training.add_argument('--decision-id', default='D-E029')
    verifying = commands.add_parser('verify')
    verifying.add_argument('--checkpoint', type=Path, required=True)
    verifying.add_argument('--member-probabilities', type=Path, required=True)
    verifying.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'train':
        if args.cpu_threads < 1:
            parser.error('CPU threads must be positive')
        train(args)
    else:
        verify(args)


if __name__ == '__main__':
    main()
