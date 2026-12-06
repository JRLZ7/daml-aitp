"""Refit the verified sixth member and extend S007's equal vote for S008."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
import traceback

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from .classifier_screen import infer, probabilities
from .common import load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .final_refit import SCOPE, check_hashes, check_probabilities, fit_svm, full_training
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import load_component, normalized_features
from .train import append_result


E052 = repo_path('outputs/E052-convnextv2-large-svm-v1')
E053 = repo_path('outputs/E053-large-six-member-equal-v1')
F002 = repo_path('outputs/F002-large-svm-all-labeled-v1')
S007 = repo_path('outputs/S007-E047-fullfit-recovery-v1')


@dataclass(frozen=True)
class Recipe:
    member: Path
    development: Path
    final_fit: Path
    prior_export: Path
    prior_validation: Path
    prior_members: int
    development_minimum: int
    export_id: str
    config_path: str
    decision: str


DEFAULT = Recipe(E052, E053, F002, S007,
                 repo_path('outputs/E047-five-model-category-v1/full-image-recheck/equal/val_predictions.csv'),
                 5, 973, 'S008-large-six-member-submission-v1', 'configs/convnextv2_large_svm.yaml', 'D-F002')
MAXVIT = Recipe(repo_path('outputs/E060-maxvit-xl-svm-v1'), repo_path('outputs/E061-maxvit-xl-seven-member-v1'),
                repo_path('outputs/F003-maxvit-xl-all-labeled-v1'), repo_path('outputs/S008-large-six-member-submission-v1'),
                E053/'val_predictions.csv', 6, 978, 'S009-maxvit-xl-seven-member-v1', 'configs/maxvit_xl_svm.yaml', 'D-F003')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def refit(config, output, recipe=DEFAULT):
    data, split = (repo_path(config['data'][name]) for name in ['directory', 'split_directory'])
    fit, val, classes, metadata = load_training_records(data, split)
    dev = read(recipe.development/'metrics.json')
    if not dev['gate_met'] or dev['correct'] < recipe.development_minimum:
        raise ValueError('Development comparison did not pass')
    comparison_inputs = read(recipe.development/'input_sha256.json')
    check_hashes(comparison_inputs)
    proof = read(recipe.member/'full-image-recheck/verification.json')
    bundle_path = recipe.member/'best_bundle.joblib'
    fresh = recipe.member/'full-image-recheck/val_predictions.csv'
    inputs = {str(bundle_path): proof['bundle_sha256'], str(fresh): proof['fresh_predictions_sha256'],
              str(recipe.member/'val_predictions.csv'): proof['reference_predictions_sha256'],
              str(recipe.prior_validation): comparison_inputs[str(recipe.prior_validation)]}
    if not proof['all_validation_labels_match']:
        raise ValueError('Large-member image verification failed')
    check_hashes(inputs)
    _, truth, arrays = load_prediction_arrays([recipe.prior_validation, fresh,
                                                recipe.development/'val_predictions.csv'], val, classes)
    actual_vote = (recipe.prior_members*arrays[0]+arrays[1])/(recipe.prior_members+1)
    np.testing.assert_allclose(actual_vote, arrays[2], rtol=0, atol=1e-5)
    np.testing.assert_array_equal(actual_vote.argmax(1), arrays[2].argmax(1))
    if int((actual_vote.argmax(1) == truth).sum()) != dev['correct']:
        raise ValueError('Fresh-image ensemble accuracy differs')
    labeled, targets = full_training(fit, val, classes, [])
    if len(labeled) != 5327:
        raise ValueError('Full labeled membership differs')
    bundle = joblib.load(bundle_path)
    _, blocks, component_hashes = load_component(config['component'], fit, val, classes, metadata)
    if any(bundle['input_sha256'].get(p) != h for p, h in component_hashes.items()):
        raise ValueError('Encoder or cached features differ')
    inputs.update(component_hashes)
    values = torch.cat(blocks)
    model, messages = fit_svm(bundle, values, targets, classes, metadata, config['seed'])
    x = normalized_features([values]).double().numpy()
    saved = output/'best_bundle.joblib'
    joblib.dump({**bundle, 'classifier': model, 'fit_scope': SCOPE, 'fitting_rows': len(labeled)}, saved)
    np.testing.assert_array_equal(probabilities(model, x, len(classes)),
                                  probabilities(joblib.load(saved)['classifier'], x, len(classes)))
    check_hashes(inputs)
    write_json(output/'input_sha256.json', inputs)
    write_json(output/'fitting_membership.json', {'ids': labeled.id.tolist(), 'scope': SCOPE})
    return {'fitting_rows': len(labeled), 'checkpoint_sha256': sha256(saved), 'warnings': messages,
            'classifier_reload_exact': True, 'verified_development_correct': dev['correct'],
            'development_examples': len(val), 'fresh_image_vote_matches': True,
            'independent_validation_accuracy': None}


def export(config, output, destination, recipe=DEFAULT):
    if destination.exists():
        raise ValueError('Submission already exists')
    prior = read(recipe.prior_export/'verification.json')
    final = read(recipe.final_fit/'verification.json')
    if not (prior.get('independent_csv_and_equal_vote_checks_passed') or
            prior.get('independent_equal_vote_check_passed')) or not final['fresh_image_vote_matches']:
        raise ValueError('Expected verified final-fit inputs')
    data = repo_path(config['data']['directory'])
    records = pd.read_csv(data/'test.csv', dtype=str)
    sample = pd.read_csv(data/'sample_submission.csv', dtype=str)
    if (list(records.columns) != ['id', 'file_path'] or list(sample.columns) != ['id', 'label'] or
            len(records) != 1340 or not records.id.is_unique or not sample.id.is_unique or set(records.id) != set(sample.id)):
        raise ValueError('Test or sample submission differs')
    if set(records.id) & set(read(recipe.final_fit/'fitting_membership.json')['ids']):
        raise ValueError('Test IDs overlap fitting IDs')
    saved = recipe.final_fit/'best_bundle.joblib'
    archive = recipe.prior_export/'member_probabilities.npz'
    prior_csv = repo_path(prior['csv'])
    original = load_config(repo_path('configs/e047_final_refit.yaml'))
    earlier = load_config(repo_path('configs/e047_fusion_heads.yaml'))
    hashes = {str(saved): final['checkpoint_sha256'], str(archive): prior['member_probabilities_sha256'],
              str(prior_csv): prior['csv_sha256'], original['protected_submission']: original['protected_submission_sha256'],
              'submissions/final/E047_fullfit_S007.csv': earlier['protected_s007_sha256']}
    old_inputs = read(recipe.prior_export/'input_sha256.json')
    image_root = (data/'images').resolve()
    test_inputs = [data/name for name in ['test.csv', 'sample_submission.csv', 'classes.csv']]
    for file in records.file_path:
        path = (image_root/file).resolve()
        if not path.is_relative_to(image_root):
            raise ValueError('Test image path escapes image root')
        test_inputs.append(path)
    old_paths = {repo_path(path).resolve(): digest for path, digest in old_inputs.items()}
    hashes.update({str(path): old_paths[path.resolve()] for path in test_inputs})
    check_hashes(hashes)
    bundle = joblib.load(saved)
    classes = bundle['classes']
    if pd.read_csv(data/'classes.csv')['label'].tolist() != classes:
        raise ValueError('Class order differs')
    # S007 is a hash-verified trusted local archive whose ID array used object dtype.
    with np.load(archive, allow_pickle=True) as previous:
        if previous['ids'].tolist() != records.id.tolist() or previous['classes'].tolist() != classes:
            raise ValueError('S007 member probability order differs')
        values = previous['probabilities']
    if values.shape != (recipe.prior_members, 1340, len(classes)):
        raise ValueError('Previous member array dimensions differ')
    for values_member in values:
        check_probabilities(values_member, len(records), len(classes))
    prior_labels = pd.read_csv(prior_csv, dtype=str)
    old_scores = values.mean(0)
    old_labels = pd.Series([classes[i] for i in old_scores.argmax(1)], index=records.id)
    if (prior_labels.id.tolist() != sample.id.tolist() or
            prior_labels.label.tolist() != sample.id.map(old_labels).tolist()):
        raise ValueError('Previous probability arrays do not reproduce their CSV')
    ids, new = infer(bundle, records, image_root, torch.device('cpu'), 4)
    if ids != records.id.tolist():
        raise ValueError('New member ID order differs')
    check_probabilities(new, len(records), len(classes))
    scores = (recipe.prior_members*old_scores+new)/(recipe.prior_members+1)
    check_probabilities(scores, len(records), len(classes))
    mapped = pd.Series([classes[i] for i in scores.argmax(1)], index=records.id)
    csv = pd.DataFrame({'id': sample.id, 'label': sample.id.map(mapped)})
    if csv.isna().any().any() or not csv.label.isin(classes).all():
        raise ValueError('Final labels differ from the class list')
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    np.savez_compressed(output/'member_probabilities.npz', probabilities=np.concatenate([values, new[None]]),
                        ids=records.id.to_numpy(dtype=str), classes=np.asarray(classes, dtype=str))
    csv.to_csv(destination, index=False, mode='x')
    pd.testing.assert_frame_equal(csv, pd.read_csv(destination, dtype=str))
    proof = {'csv': str(destination), 'rows': len(csv), 'csv_sha256': sha256(destination),
            'sample_order_and_labels_verified': True, 'member_probabilities_sha256': sha256(output/'member_probabilities.npz'),
            's007_preserved': True, 'prior_submission_preserved': True,
            'differing_labels_vs_prior': int((csv.label != prior_labels.label).sum()),
            'test_accuracy': None, 'uploaded': False}
    if recipe == DEFAULT:
        proof['differing_labels_vs_s007'] = proof['differing_labels_vs_prior']
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['refit', 'export'])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--maxvit-xl', action='store_true')
    args = parser.parse_args()
    if args.operation == 'export' and args.output is None:
        parser.error('export requires --output')
    recipe = MAXVIT if args.maxvit_xl else DEFAULT
    config = load_config(repo_path(recipe.config_path))
    torch.set_num_threads(config['cpu_threads'])
    fitting = args.operation == 'refit'
    name = recipe.final_fit.name if fitting else recipe.export_id
    output, provenance = reserve_run(name)
    row = result_row(name, 'Codex', provenance, 'equal_vote_final_'+args.operation, recipe.development.name, recipe.decision)
    row.update(hypothesis='Apply the verified equal-vote recipe to all labeled fitting rows',
               reference_run=recipe.development.name)
    start = time.perf_counter()
    try:
        snapshot_sources(output)
        write_json(output/'config.json', {**config, 'operation': args.operation, 'output': str(args.output)})
        with threadpool_limits(limits=config['cpu_threads']):
            proof = refit(config, output, recipe) if fitting else export(config, output, args.output, recipe)
        write_json(output/'verification.json', proof)
        row['status'] = 'completed'
        print(json.dumps(proof), flush=True)
    except Exception:
        (output/'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        row['train_minutes'] = (time.perf_counter()-start)/60
        append_result(row)


if __name__ == '__main__':
    main()
