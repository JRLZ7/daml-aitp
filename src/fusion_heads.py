"""Compare matched linear and nonlinear classifiers on the existing E047 features."""

import argparse
import json
from pathlib import Path
from statistics import median
from importlib.metadata import version
import time
import traceback

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .category_voting import checked_manifest
from .common import load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .final_refit import check_hashes
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import load_component, normalized_features
from .regularization import paired_comparison
from .train import append_result


def fit_head(x, y, train, config, kind, classes, epochs, stop=None):
    torch.manual_seed(config['seed'])
    if kind == 'linear':
        model = nn.Linear(x.shape[1], classes)
    else:
        width = config['hidden_units']
        model = nn.Sequential(nn.Linear(x.shape[1], width), nn.LayerNorm(width), nn.GELU(),
                              nn.Dropout(config['dropout']), nn.Linear(width, classes))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'],
                                  weight_decay=config['weight_decay'])
    loader = DataLoader(TensorDataset(x[train], y[train]), batch_size=config['batch_size'],
                        shuffle=True, generator=torch.Generator().manual_seed(config['seed']))
    history, best_loss, best_epoch = [], float('inf'), 0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.
        for batch, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(batch), targets)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite classifier loss')
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        record = {'epoch': epoch, 'training_loss': total / len(train)}
        history.append(record)
        if stop is not None:
            model.eval()
            with torch.inference_mode():
                score = float(nn.functional.cross_entropy(model(x[stop]), y[stop]))
            record['inner_stop_loss'] = score
            if not np.isfinite(score):
                raise ValueError('Nonfinite inner stopping loss')
            if score < best_loss:
                best_loss, best_epoch = score, epoch
            if epoch - best_epoch >= config['patience']:
                break
    return model.eval(), best_epoch if stop is not None else epochs, history


@torch.inference_mode()
def predict(model, values):
    probs = model(values).softmax(1).numpy()
    if not np.isfinite(probs).all():
        raise ValueError('Nonfinite classifier probabilities')
    return probs


def run(config, output):
    torch.set_num_threads(config['cpu_threads'])
    source = load_config(repo_path(config['source_config']))
    mp, ip = map(repo_path, [source['source_manifest'], source['source_inputs']])
    protected = {str(mp): source['source_manifest_sha256'], str(ip): source['source_inputs_sha256'],
                 source['protected_submission']: source['protected_submission_sha256'],
                 'submissions/final/E047_fullfit_S007.csv': config['protected_s007_sha256']}
    check_hashes(protected)
    manifest = checked_manifest(mp)
    sources = json.loads(ip.read_text())
    check_hashes(sources)
    fit, val, classes, metadata = load_training_records(repo_path(source['data_directory']),
                                                         repo_path(source['split_directory']))
    specs = manifest['config']['members']
    if (classes != manifest['classes'] or metadata != manifest['split_metadata'] or
            [member['name'] for member in specs] != source['expected_members']):
        raise ValueError('E047 cache class, split or member mismatch')
    fitting, validation = [], []
    for spec in specs:
        checkpoint, blocks, hashes = load_component(spec['component'], fit, val, classes, metadata)
        if any(sources.get(path) != digest for path, digest in hashes.items()):
            raise ValueError('Source cache differs from verified E047')
        fitting.append(blocks[0])
        validation.append(blocks[1])
        del checkpoint
    # Scale both heads identically to give each normalized feature block the same weight.
    scale = (sum(block.shape[1] for block in fitting) / len(fitting)) ** .5
    x, val_x = normalized_features(fitting) * scale, normalized_features(validation) * scale
    y = torch.tensor([classes.index(label) for label in fit.label])
    splitter = StratifiedKFold(config['folds'], shuffle=True, random_state=config['seed'])
    folds = []
    for fold, (outer_fit, outer_score) in enumerate(splitter.split(x, y)):
        inner = StratifiedShuffleSplit(n_splits=1, test_size=config['early_stop_fraction'],
                                      random_state=config['seed'] + fold)
        train, stop = next(inner.split(x[outer_fit], y[outer_fit]))
        folds.append((outer_fit, outer_score, outer_fit[train], outer_fit[stop]))
    write_json(output/'fitting_folds.json', [{name: fit.id.iloc[indices].tolist() for name, indices in
                zip(['outer_fit', 'outer_score', 'inner_fit', 'inner_stop'], fold)} for fold in folds])
    heads, reports, paths = {}, {}, {}
    for kind in ['linear', 'mlp']:
        folder = output/kind
        folder.mkdir()
        records, oof = [], np.zeros((len(fit), len(classes)))
        for i, (outer_fit, outer_score, train, stop) in enumerate(folds, 1):
            _, epoch, history = fit_head(x, y, train, config, kind, len(classes), config['max_epochs'], stop)
            model, _, _ = fit_head(x, y, outer_fit, config, kind, len(classes), epoch)
            oof[outer_score] = predict(model, x[outer_score])
            correct = int((oof[outer_score].argmax(1) == y[outer_score].numpy()).sum())
            records.append({'fold': i, 'selected_epoch': epoch, 'correct': correct,
                            'examples': len(outer_score), 'inner_history': history})
        epochs = int(median(record['selected_epoch'] for record in records))
        model, _, history = fit_head(x, y, np.arange(len(x)), config, kind, len(classes), epochs)
        heads[kind] = model
        reports[kind] = {'folds': records, 'fitting_oof_correct': int((oof.argmax(1) == y.numpy()).sum()),
                         'fitting_oof_examples': len(y), 'final_epochs': epochs, 'final_history': history}
        paths[kind] = folder/'head.pt'
        torch.save({'head': model.state_dict(), 'kind': kind, 'classes': classes, 'epochs': epochs,
                    'config': config, 'feature_dimensions': [block.shape[1] for block in fitting],
                    'feature_scale': scale, 'source_manifest_sha256': protected[str(mp)]}, paths[kind])
    # Both heads are fully trained before any shared validation predictions are loaded or scored.
    reference_dir = mp.parent/'full-image-recheck'
    ref_path = repo_path(config['reference_predictions'])
    if ref_path != reference_dir/'equal/val_predictions.csv':
        raise ValueError('Reference is not the verified E047 equal export')
    protected[str(ref_path)] = config['reference_sha256']
    check_hashes({str(ref_path): config['reference_sha256']})
    ids, targets, arrays = load_prediction_arrays([ref_path], val, classes)
    if int((arrays[0].argmax(1) == targets).sum()) != 968:
        raise ValueError('E047 validation control differs')
    reference = pd.read_csv(ref_path, dtype={'id': str})
    for kind, model in heads.items():
        probs = predict(model, val_x)
        model.load_state_dict(torch.load(paths[kind], weights_only=True)['head'])
        np.testing.assert_array_equal(predict(model, val_x), probs)
        folder = output/kind
        reports[kind].update(save_validation(folder, ids, targets, probs, classes),
                             checkpoint_sha256=sha256(paths[kind]), reload_matches=True)
        reports[kind]['paired_vs_e047'] = paired_comparison(reference, pd.read_csv(folder/'val_predictions.csv', dtype={'id': str}))
        write_json(folder/'metrics.json', reports[kind])
    linear, mlp = reports['linear'], reports['mlp']
    margin = mlp['correct'] - max(968, linear['correct'])
    fold_wins = sum(m['correct'] > l['correct'] for m, l in zip(mlp['folds'], linear['folds']))
    summary = {'e047_correct': 968, 'examples': len(val), 'linear_correct': linear['correct'],
               'mlp_correct': mlp['correct'], 'fitting_fold_wins': fold_wins,
               'margin_over_both_baselines': margin, 'promotion_gate_met':
               margin >= config['promotion_margin_correct'] and fold_wins >= 2 and
               mlp['fitting_oof_correct'] > linear['fitting_oof_correct']}
    summary['paired_mlp_vs_linear'] = paired_comparison(*[
        pd.read_csv(output/kind/'val_predictions.csv', dtype={'id': str}) for kind in ['linear', 'mlp']])
    check_hashes({**sources, **protected})
    write_json(output/'input_sha256.json', {**sources, **protected})
    write_json(output/'comparison.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--owner', required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    output, provenance = reserve_run(args.run_id)
    started = time.perf_counter()
    row = result_row(args.run_id, args.owner, provenance, 'matched_linear_and_mlp_fusion',
                     'E047-pinned-five-feature-caches', 'D-E049')
    row.update(hypothesis='One neural hidden layer improves combined features versus matched linear head',
               reference_run='E047-five-model-category-v1-equal')
    completion = {'status': 'failed'}
    try:
        snapshot_sources(output)
        write_json(output/'config.json', config)
        write_json(output/'environment.json', {key: version(key) for key in ['torch', 'numpy', 'pandas', 'scikit-learn']})
        summary = run(config, output)
        completion = {'status': 'completed', **summary}
        row.update(status='completed', val_accuracy=summary['mlp_correct']/summary['examples'],
                   val_examples=summary['examples'])
    except Exception:
        (output/'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        row['train_minutes'] = (time.perf_counter()-started)/60
        try:
            append_result(row)
        except Exception:
            completion = {'status': 'failed', 'reason': 'Could not append experiment result'}
            raise
        finally:
            write_json(output/'completion.json', completion)
            print(json.dumps(completion), flush=True)


if __name__ == '__main__':
    main()
