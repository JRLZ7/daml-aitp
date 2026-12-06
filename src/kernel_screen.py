"""Finite nonlinear/fused ImageNet feature screen with conditional confirmation."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import normalize
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
import torch

from .common import ROOT, git_state, sha256, write_json
from .dataset import load_training_records
from .regularization import check_cached_batch, paired_comparison
from .train import append_result


SOURCES = {
    'v2': 'outputs/E021-convnextv2-frozen-v1',
    'v1': 'outputs/E013-convnext-frozen-v1',
}


def combine_features(blocks):
    """Equal encoder contribution; each normalization uses its own row only."""
    if not blocks or len({len(b) for b in blocks}) != 1:
        raise ValueError('Feature blocks must be nonempty and row aligned')
    if any(b.ndim != 2 or not np.isfinite(b).all() for b in blocks):
        raise ValueError('Invalid feature matrix')
    return np.ascontiguousarray(np.concatenate([normalize(b) for b in blocks], axis=1)
                               / np.sqrt(len(blocks)), dtype=np.float64)


def load_banks():
    fit, val, classes, metadata = load_training_records(ROOT / 'data/raw', ROOT / 'splits')
    banks, lineage = {}, {}
    all_ids = fit.id.tolist() + val.id.tolist()
    for name, relative in SOURCES.items():
        directory = ROOT / relative
        cache = torch.load(directory / 'features.pt', weights_only=True, map_location='cpu')
        if cache['classes'] != classes or cache['split_metadata'] != metadata:
            raise ValueError('Source cache classes/split differ')
        for key, records in [('train', fit), ('validation', val)]:
            check_cached_batch(cache['batches'][key], records, classes)
        banks[name] = torch.cat([cache['batches']['train'][0], cache['batches']['validation'][0]]).numpy()
        metrics = json.loads((directory / 'metrics.json').read_text())
        if sha256(directory / 'best.pt') != metrics['checkpoint_sha256']:
            raise ValueError('Source checkpoint checksum mismatch')
        lineage[name] = {'checkpoint': relative + '/best.pt', 'checkpoint_sha256': metrics['checkpoint_sha256'],
                         'features_sha256': sha256(directory / 'features.pt'), 'preprocessing': cache['preprocessing'],
                         'pretrained_source': cache['source']}
    labels = np.array([classes.index(c) for c in pd.concat([fit, val]).label])
    return fit, val, classes, metadata, all_ids, labels, banks, lineage


def save_labels(output, ids, targets, predicted, classes):
    frame = pd.DataFrame({'id': ids, 'true_label': [classes[i] for i in targets],
                          'pred_label': [classes[i] for i in predicted]})
    frame.to_csv(output / 'val_predictions.csv', index=False)
    matrix = confusion_matrix(targets, predicted, labels=np.arange(len(classes)))
    pd.DataFrame(matrix, index=classes, columns=classes).rename_axis('true_label').to_csv(output / 'confusion_matrix.csv')
    per_class = pd.DataFrame({'label': classes, 'count': matrix.sum(1), 'correct': matrix.diagonal()})
    per_class['accuracy'] = per_class.correct / per_class['count']
    per_class.to_csv(output / 'per_class.csv', index=False)
    return {'correct': int((predicted == targets).sum()), 'val_accuracy': float((predicted == targets).mean()),
            'val_examples': len(targets)}


def fit_one(run_id, encoders, c, fit_ids, val_ids, classes, all_ids, labels, banks,
            lineage, split_metadata, reference, provenance, owner, decision):
    output = ROOT / 'outputs' / run_id
    output.mkdir(exist_ok=False)
    started = time.perf_counter()
    lookup = {identifier: index for index, identifier in enumerate(all_ids)}
    train_index = np.array([lookup[i] for i in fit_ids])
    val_index = np.array([lookup[i] for i in val_ids])
    if set(fit_ids) & set(val_ids):
        raise ValueError('Fitting/validation overlap')
    config = {'encoders': encoders, 'C': c, 'kernel': 'rbf', 'gamma': 1.0,
              'normalization': 'Per-row L2 per encoder, concatenate, divide by sqrt(encoder count)',
              'probability': False, 'break_ties': True, 'tolerance': .001, 'max_iter': -1,
              'classes': classes, 'split_metadata': split_metadata, 'source': {k: lineage[k] for k in encoders},
              'reference_predictions': str(reference.relative_to(ROOT))}
    write_json(output / 'config.json', config)
    write_json(output / 'git.json', provenance)
    row = {'run_id': run_id, 'date': datetime.now(ZoneInfo('America/New_York')).date().isoformat(),
           'owner': owner, 'decision_id': decision, 'hypothesis': 'Nonlinear decision boundaries and fused representations improve generalization',
           'reference_run': reference.parent.name, 'status': 'failed', 'code_commit': provenance['commit'],
           'dirty_worktree': provenance['dirty'], 'config_path': f'outputs/{run_id}/config.json',
           'split_metadata_path': 'splits/metadata.json' if decision == 'D-E023' else 'outputs/E020-view-confirm-v1/split/metadata.json',
           'seed': split_metadata.get('seed', 42), 'architecture': '+'.join(encoders) + '_rbf_svm',
           'pretrained_source': ';'.join(lineage[k]['pretrained_source']['identifier'] for k in encoders),
           'artifacts_path': f'outputs/{run_id}',
           'notes_path': 'experiments/notes/E023-kernel-screen-v1.md'}
    try:
        x_train = combine_features([banks[k][train_index] for k in encoders])
        x_val = combine_features([banks[k][val_index] for k in encoders])
        estimator = SVC(C=c, kernel='rbf', gamma=1., cache_size=1024, probability=False,
                        break_ties=True, random_state=42, tol=.001)
        with threadpool_limits(limits=4):
            estimator.fit(x_train, labels[train_index])
            predicted = estimator.predict(x_val)
            fitting_accuracy = float((estimator.predict(x_train) == labels[train_index]).mean())
        assert np.array_equal(estimator.classes_, np.arange(len(classes)))
        metrics = save_labels(output, val_ids, labels[val_index], predicted, classes)
        metrics.update(fitting_accuracy=fitting_accuracy, support_vectors=int(estimator.n_support_.sum()),
                       paired_vs_reference=paired_comparison(pd.read_csv(reference), pd.read_csv(output / 'val_predictions.csv')))
        joblib.dump({'estimator': estimator, 'config': config}, output / 'model.joblib')
        loaded = joblib.load(output / 'model.joblib')
        assert np.array_equal(loaded['estimator'].predict(x_val), predicted)
        metrics.update(model_sha256=sha256(output / 'model.joblib'), saved_model_all_labels_reproduce=True,
                       train_minutes=(time.perf_counter() - started) / 60, converged=estimator.fit_status_ == 0)
        if not metrics['converged']:
            raise ValueError('SVM did not converge')
        write_json(output / 'metrics.json', metrics)
        row.update(status='completed', val_accuracy=metrics['val_accuracy'], val_examples=len(val_ids), train_minutes=metrics['train_minutes'])
    except Exception:
        (output / 'failure.txt').write_text(traceback.format_exc())
        append_result(row)
        raise
    append_result(row)
    print(f"{run_id}: {metrics['correct']}/{len(val_ids)} = {metrics['val_accuracy']:.4%}", flush=True)
    return {'run_id': run_id, 'encoders': encoders, 'C': c, **metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--owner', required=True)
    args = parser.parse_args()
    suite = ROOT / 'outputs/E023-kernel-screen-v1'
    if not (ROOT / 'experiments/notes/E023-kernel-screen-v1.md').is_file():
        parser.error('Missing predeclared note')
    existing = pd.read_csv(ROOT / 'experiments/results.csv').run_id.tolist()
    if any(i.startswith(('E023-', 'E024-')) for i in existing):
        parser.error('Experiment already registered; reserve new IDs')
    suite.mkdir(exist_ok=False)
    provenance = git_state()
    write_json(suite / 'git.json', provenance)
    (suite / 'environment.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    torch.set_num_threads(4)
    fit, val, classes, metadata, all_ids, labels, banks, lineage = load_banks()
    write_json(suite / 'source.json', lineage)
    reference = ROOT / 'outputs/E021-convnextv2-frozen-v1/val_predictions.csv'
    results = []
    for encoders in [['v2'], ['v2', 'v1']]:
        for c in [10., 100.]:
            run_id = f'E023-{"-".join(encoders)}-C{int(c)}-v1'
            results.append(fit_one(run_id, encoders, c, fit.id.tolist(), val.id.tolist(), classes,
                all_ids, labels, banks, lineage, metadata, reference, provenance, args.owner, 'D-E023'))
    best = min(results, key=lambda r: (-r['correct'], len(r['encoders']), r['C']))
    summary = {'runs': results, 'winner': best['run_id'], 'confirmation_eligible': best['correct'] >= 969,
               'selection_bias_note': 'Finite selected comparison; not an independent test estimate'}
    write_json(suite / 'summary.json', summary)
    if summary['confirmation_eligible']:
        fit2, val2, classes2, metadata2 = load_training_records(ROOT / 'data/raw', ROOT / 'outputs/E020-view-confirm-v1/split')
        assert classes2 == classes and metadata2['seed'] == 1337
        confirmed = fit_one('E024-kernel-confirm-v1', best['encoders'], best['C'], fit2.id.tolist(), val2.id.tolist(),
            classes, all_ids, labels, banks, lineage, metadata2, ROOT / 'outputs/E022-v2-confirm-v1/val_predictions.csv',
            provenance, args.owner, 'D-E024')
        summary['confirmation'] = confirmed
        summary['confirmation_improves'] = confirmed['correct'] > 944
        write_json(suite / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
