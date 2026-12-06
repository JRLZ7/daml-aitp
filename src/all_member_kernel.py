"""Test a joint kernel head on the seven existing features against E062."""

import json
import time
import traceback

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from .category_voting import checked_manifest
from .common import load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .final_refit import check_hashes
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import load_component, normalized_features
from .kernel_fusion import MINIMUM_GAIN, TEMPERATURE, ensemble, fitting_selection, kernel_predict, similarity
from .member_pooling import RUN_ID as MEMBER_ARCHIVE, base_weights
from .regularization import paired_comparison
from .seven_member_vote import read
from .train import append_result
from .uncertainty_vote import MEMBERS, RUN_ID as REFERENCE


RUN_ID = 'E067-all-member-kernel-v1'
RECIPES = ({'blocks': 7, 'kernel': 'linear', 'alpha': 1.0},
           {'blocks': 7, 'kernel': 'rbf', 'alpha': 0.1, 'gamma': 2.0},
           {'blocks': 7, 'kernel': 'rbf', 'alpha': 1.0, 'gamma': 2.0})
WEIGHTS = (0.15, 0.25, 0.40)


def evaluate(output):
    source = load_config(repo_path('configs/e047_final_refit.yaml'))
    fit, val, classes, metadata = load_training_records(repo_path(source['data_directory']), repo_path(source['split_directory']))
    manifest_path, provenance_path = [repo_path(source[key]) for key in ('source_manifest', 'source_inputs')]
    check_hashes({str(manifest_path): source['source_manifest_sha256'], str(provenance_path): source['source_inputs_sha256']})
    manifest = checked_manifest(manifest_path)
    specs = [item['component'] for item in manifest['config']['members']]
    specs.extend(load_config(repo_path(config))['component'] for config, _ in MEMBERS)
    archive_dir = repo_path('outputs')/MEMBER_ARCHIVE
    stored_inputs = {**read(provenance_path), **read(archive_dir/'input_sha256.json')}
    references, queries, hashes = [], [], {}
    for spec in specs:
        _, (fitting, validation), inputs = load_component(spec, fit, val, classes, metadata)
        if any(stored_inputs.get(path) != digest for path, digest in inputs.items()):
            raise ValueError('Feature cache differs from the verified seven-member sources')
        hashes.update(inputs)
        references.append(normalized_features([fitting]).numpy())
        queries.append(normalized_features([validation]).numpy())
    base_dir = repo_path('outputs')/REFERENCE
    metrics = read(base_dir/'metrics.json')
    rule = read(base_dir/'selection.json')['selected']
    if rule is None or rule != metrics['selected'] or not metrics['gate_met']:
        raise ValueError('Missing fixed E062 control')
    archive_path = archive_dir/'member_fitting_probabilities.npz'
    folds_path = manifest_path.parent/'fitting_oof_folds.json'
    check_hashes({str(folds_path): stored_inputs[str(folds_path)]})
    folds = read(folds_path)
    with np.load(archive_path, allow_pickle=False) as archive:
        fit_ids = archive['ids']
        fitting_targets, fold_ids = archive['targets'], archive['folds']
        if (fit_ids.tolist() != fit.id.tolist() or archive['classes'].tolist() != classes or
                fitting_targets.tolist() != [classes.index(label) for label in fit['label']]):
            raise ValueError('The member cache has different fitting rows or classes')
        for fold in folds:
            if (set(fit_ids[fold_ids == fold['fold']]) != set(fold['heldout_ids']) or
                    set(fit_ids[fold_ids != fold['fold']]) != set(fold['fitting_ids'])):
                raise ValueError('Cached fitting fold membership differs')
        control = base_weights(archive['probabilities'], rule)[0]
    selection = fitting_selection(output, control, fitting_targets, fold_ids, folds, references,
                                  recipes=RECIPES, weights=WEIGHTS)
    expected = [row['seven_correct']+gain for row, gain in zip(read(base_dir/'selection.json')['equal_fitting_folds'],
                                                            rule['fold_deltas'], strict=True)]
    if selection['baseline_folds'] != expected:
        raise ValueError('Cached fitting predictions differ from E062')
    write_json(output/'selection.json', selection)

    path = base_dir/'val_predictions.csv'
    ids, targets, (control,) = load_prediction_arrays([path], val, classes)
    if int((control.argmax(1) == targets).sum()) != metrics['correct']:
        raise ValueError('Shared validation control differs')
    selected = selection['selected']
    standalone = None
    scores = control
    if selected is not None:
        candidate = kernel_predict(similarity(references, references, 7), similarity(references, queries, 7),
                                   fitting_targets, len(classes), selected['recipe'])
        standalone = int((candidate.argmax(1) == targets).sum())
        scores = ensemble(control, candidate, selected['weight'])
    val_metrics = save_validation(output, ids, targets, scores, classes)
    paired = paired_comparison(pd.read_csv(path, dtype={'id': str}), pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    gain = paired['net_correct']
    hashes.update({str(file): sha256(file) for file in (archive_path, folds_path, path, manifest_path, provenance_path)})
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    return {**val_metrics, 'selected': selected, 'baseline_correct': metrics['correct'], 'correct_gain': gain,
            'standalone_correct': standalone, 'paired': paired, 'gate_met': selected is not None and gain >= MINIMUM_GAIN}


def main():
    started = time.perf_counter()
    output, provenance = reserve_run(RUN_ID)
    row = result_row(RUN_ID, 'Codex', provenance, 'seven_feature_kernel', REFERENCE, 'D-E067')
    row.update(hypothesis='Training jointly on all seven feature sets complements E062', reference_run=REFERENCE)
    completion = {'status': 'failed'}
    try:
        torch.set_num_threads(4)
        snapshot_sources(output)
        write_json(output/'config.json', {'reference': REFERENCE, 'recipes': RECIPES, 'weights': WEIGHTS,
                   'temperature': TEMPERATURE, 'minimum_gain': MINIMUM_GAIN, 'fitting_source': MEMBER_ARCHIVE})
        with threadpool_limits(limits=4):
            metrics = evaluate(output)
        write_json(output/'metrics.json', metrics)
        row.update(status='completed', val_accuracy=metrics['val_accuracy'], val_examples=metrics['val_examples'])
        completion = {'status': 'completed', **metrics}
        print(json.dumps(completion), flush=True)
    except Exception:
        (output/'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        row['train_minutes'] = (time.perf_counter()-started)/60
        append_result(row)
        write_json(output/'completion.json', completion)


if __name__ == '__main__':
    main()
