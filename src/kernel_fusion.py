"""Test a kernel classifier as a complement to the verified E062 ensemble."""

import itertools
import json
import time
import traceback

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import torch

from .common import load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .final_refit import check_hashes
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import load_component, normalized_features
from .regularization import paired_comparison
from .seven_member_vote import compare, read
from .train import append_result
from .uncertainty_vote import MEMBERS, RUN_ID as REFERENCE, combine


RUN_ID = 'E064-kernel-fusion-v1'
VIT_CONFIG = 'configs/vit_large_svm.yaml'
RECIPES = ({'blocks': 2, 'kernel': 'linear', 'alpha': 1.0},
           {'blocks': 3, 'kernel': 'linear', 'alpha': 1.0},
           {'blocks': 3, 'kernel': 'rbf', 'alpha': 0.1, 'gamma': 2.0})
WEIGHTS = (0.10, 0.20, 0.30)
TEMPERATURE = 0.10
MINIMUM_GAIN = 3


def similarity(references, queries, count):
    return sum(query @ reference.T for reference, query in zip(references[:count], queries[:count], strict=True))/count


def kernel(scores, recipe):
    if recipe['kernel'] == 'rbf':
        return np.exp(-2*recipe['gamma']*(1-np.clip(scores, -1, 1)))
    return scores


def kernel_predict(train_similarity, query_similarity, train_targets, class_count, recipe):
    gram = kernel(train_similarity, recipe).astype(np.float64)
    gram[np.diag_indices_from(gram)] += recipe['alpha']
    labels = np.eye(class_count, dtype=np.float64)[train_targets]
    coefficients = solve(gram, labels, assume_a='pos')
    return softmax((kernel(query_similarity, recipe) @ coefficients)/TEMPERATURE, axis=1)


def ensemble(control, member, weight):
    return (1-weight)*control + weight*member


def fitting_selection(output, control, targets, fold_ids, folds, features, recipes=RECIPES, weights=WEIGHTS):
    similarities = {count: similarity(features, features, count) for count in {recipe['blocks'] for recipe in recipes}}
    out_of_fold = np.empty((len(recipes), *control.shape), dtype=np.float64)
    heldout_masks = [fold_ids == fold['fold'] for fold in folds]
    for heldout in heldout_masks:
        training = ~heldout
        for i, recipe in enumerate(recipes):
            scores = similarities[recipe['blocks']]
            out_of_fold[i, heldout] = kernel_predict(scores[np.ix_(training, training)], scores[np.ix_(heldout, training)],
                                                     targets[training], control.shape[1], recipe)
    before = control.argmax(1)
    candidates = []
    for index, weight in itertools.product(range(len(recipes)), weights):
        prediction = ensemble(control, out_of_fold[index], weight).argmax(1)
        delta = (prediction == targets).astype(int) - (before == targets)
        gains = [int(delta[heldout].sum()) for heldout in heldout_masks]
        candidates.append({'recipe_index': index, 'recipe': recipes[index], 'weight': weight,
                           'correct_gain': sum(gains), 'fold_gains': gains,
                           'positive_folds': sum(gain > 0 for gain in gains),
                           'changed': int((before != prediction).sum()),
                           'fixed': int((delta == 1).sum()), 'regressed': int((delta == -1).sum())})
    candidates.sort(key=lambda entry: (-entry['correct_gain'], entry['changed'], entry['weight'], entry['recipe_index']))
    selected = next((entry for entry in candidates
                     if entry['positive_folds'] >= 2 and entry['correct_gain'] >= MINIMUM_GAIN), None)
    np.savez_compressed(output/'fitting_probabilities.npz', baseline=control, candidates=out_of_fold,
                        targets=targets, fold_ids=fold_ids)
    return {'selected': selected, 'candidates': candidates,
            'baseline_folds': [int((before[heldout] == targets[heldout]).sum()) for heldout in heldout_masks],
            'standalone_correct': (out_of_fold.argmax(2) == targets[None]).sum(1).tolist()}


def evaluate(output):
    control_dir = repo_path('outputs')/REFERENCE
    control_metrics = read(control_dir/'metrics.json')
    control_rule = read(control_dir/'selection.json')['selected']
    if control_rule is None or control_rule != control_metrics['selected'] or not control_metrics['gate_met']:
        raise ValueError('E062 control rule did not pass validation')
    config = load_config(repo_path('configs/e047_final_refit.yaml'))
    fit, val, classes, metadata = load_training_records(repo_path(config['data_directory']), repo_path(config['split_directory']))
    vit_spec = load_config(repo_path(VIT_CONFIG))['component']
    _, (vit_fit, vit_val), vit_inputs = load_component(vit_spec, fit, val, classes, metadata)
    vit_pins = read(repo_path('outputs/E055-vit-large-svm-v1/input_sha256.json'))
    if any(vit_pins.get(path) != digest for path, digest in vit_inputs.items()):
        raise ValueError('ViT Large features differ from the E055 inputs')

    def lock(six, extra, targets, fold_ids, counts, train_features):
        features = [normalized_features([block]).numpy() for block in [*train_features, vit_fit]]
        selection = fitting_selection(output, combine(six, extra, control_rule)[0], targets, fold_ids, counts, features)
        expected = [item['seven_correct']+gain for item, gain in zip(counts, control_rule['fold_deltas'], strict=True)]
        if selection['baseline_folds'] != expected:
            raise ValueError('Fitting baseline does not reproduce E062')
        write_json(output/'selection.json', selection)

    parity = output/'equal_vote_recheck'
    parity.mkdir()
    compare(parity, MEMBERS, fitting_selector=lock)
    selection = read(output/'selection.json')['selected']
    paths = [repo_path('outputs/E053-large-six-member-equal-v1/val_predictions.csv'),
             repo_path('outputs')/MEMBERS[1][1]/'val_predictions.csv', control_dir/'val_predictions.csv']
    hashes = {str(path): sha256(path) for path in [*paths, control_dir/'metrics.json', control_dir/'selection.json']}
    hashes.update(vit_inputs)
    ids, targets, (six, extra, control) = load_prediction_arrays(paths, val, classes)
    expected = combine(six, extra, control_rule)[0]
    np.testing.assert_allclose(control, expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(control.argmax(1), expected.argmax(1))
    if int((control.argmax(1) == targets).sum()) != control_metrics['correct']:
        raise ValueError('Validation baseline does not reproduce E062')
    candidate = control
    standalone = None
    if selection is not None:
        references, queries = [], []
        pinned = read(parity/'input_sha256.json')
        for member_config, _ in MEMBERS:
            spec = load_config(repo_path(member_config))['component']
            _, (training, validation), inputs = load_component(spec, fit, val, classes, metadata)
            if any(pinned.get(path) != digest for path, digest in inputs.items()):
                raise ValueError('Feature inputs differ from fitting selection')
            hashes.update(inputs)
            references.append(training)
            queries.append(validation)
        references = [normalized_features([block]).numpy() for block in [*references, vit_fit]]
        queries = [normalized_features([block]).numpy() for block in [*queries, vit_val]]
        fitting_targets = np.asarray([classes.index(label) for label in fit['label']])
        recipe = selection['recipe']
        block_count = recipe['blocks']
        member = kernel_predict(similarity(references, references, block_count), similarity(references, queries, block_count),
                                fitting_targets, len(classes), recipe)
        standalone = int((member.argmax(1) == targets).sum())
        candidate = ensemble(control, member, selection['weight'])
    metrics = save_validation(output, ids, targets, candidate, classes)
    paired = paired_comparison(pd.read_csv(paths[-1], dtype={'id': str}),
                               pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    gain = metrics['correct']-control_metrics['correct']
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    return {**metrics, 'selected': selection, 'baseline_correct': control_metrics['correct'],
            'correct_gain': gain, 'paired': paired, 'standalone_correct': standalone,
            'gate_met': selection is not None and gain >= MINIMUM_GAIN}


def main():
    started = time.perf_counter()
    output, provenance = reserve_run(RUN_ID)
    row = result_row(RUN_ID, 'Codex', provenance, 'kernel_fusion', REFERENCE, 'D-E064')
    row.update(hypothesis='A jointly fitted kernel adds information to the fixed E062 vote', reference_run=REFERENCE)
    completion = {'status': 'failed'}
    try:
        torch.set_num_threads(4)
        snapshot_sources(output)
        write_json(output/'config.json', {'reference': REFERENCE, 'members': MEMBERS, 'vit_config': VIT_CONFIG,
                   'recipes': RECIPES, 'temperature': TEMPERATURE, 'weights': WEIGHTS,
                   'minimum_fitting_gain': MINIMUM_GAIN, 'minimum_validation_gain': MINIMUM_GAIN})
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
