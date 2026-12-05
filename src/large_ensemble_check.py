"""Predeclared equal-vote comparisons using fixed large-encoder SVMs."""

import argparse
import json
from pathlib import Path
import time
import traceback

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from .category_voting import checked_manifest
from .classifier_screen import probabilities
from .common import load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .final_refit import check_hashes, fit_svm
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import load_component, normalized_features
from .regularization import paired_comparison
from .train import append_result


def compare(output, config, svm_dir, replaced_member=None, minimum_correct=973):
    source = load_config(repo_path('configs/e047_final_refit.yaml'))
    reference = load_config(repo_path('configs/e047_fusion_heads.yaml'))
    mp = repo_path(source['source_manifest'])
    fit, val, classes, metadata = load_training_records(repo_path(source['data_directory']),
                                                         repo_path(source['split_directory']))
    fold_path = mp.parent/'fitting_oof_folds.json'
    manifest = checked_manifest(mp)
    if classes != manifest['classes'] or metadata != manifest['split_metadata']:
        raise ValueError('E047 split or classes differ')
    paths = [mp.parent/f"{member['name']}_fitting_oof_predictions.csv" for member in manifest['members']]
    audits = json.loads(repo_path('experiments/metrics/A001-e047-error-audit/audit.json').read_text())
    recorded = {Path(path).name: digest for path, digest in audits['inputs_sha256'].items()}
    ref_path = repo_path(reference['reference_predictions'])
    svm_path, svm_predictions = svm_dir/'best_bundle.joblib', svm_dir/'val_predictions.csv'
    svm_metrics = json.loads((svm_dir/'metrics.json').read_text())
    hashes = {str(p): recorded[p.name] for p in [fold_path, *paths]}
    hashes.update({str(mp): source['source_manifest_sha256'], str(ref_path): reference['reference_sha256'],
                   str(svm_path): svm_metrics['bundle_sha256'], str(svm_predictions): sha256(svm_predictions),
                   source['protected_submission']: source['protected_submission_sha256'],
                   'submissions/final/E047_fullfit_S007.csv': reference['protected_s007_sha256']})
    check_hashes(hashes)
    ids, targets, arrays = load_prediction_arrays(paths, fit, classes)
    baseline = np.mean(arrays, 0)
    replaced_index = ([member['name'] for member in manifest['members']].index(replaced_member)
                      if replaced_member else None)
    retained_oof = sum(array for index, array in enumerate(arrays) if index != replaced_index)
    member_count = len(paths) + int(replaced_index is None)
    _, blocks, inputs = load_component(config['component'], fit, val, classes, metadata)
    bundle = joblib.load(svm_path)
    if any(bundle['input_sha256'].get(p) != h for p, h in inputs.items()):
        raise ValueError('SVM cache provenance differs')
    hashes.update(inputs)
    coverage = np.zeros(len(targets), dtype=int)
    folds = json.loads(fold_path.read_text())
    fitted_folds = json.loads((svm_dir/'fitting_cv_folds.json').read_text())
    if folds != fitted_folds:
        raise ValueError('E052 used different fitting folds')
    reports = []
    with threadpool_limits(limits=config['cpu_threads']):
        for fold in folds:
            train, held = set(fold['fitting_ids']), set(fold['heldout_ids'])
            if train & held or train | held != set(ids):
                raise ValueError('Invalid E047 fitting partition')
            a, b = [np.isin(ids, list(part)) for part in [train, held]]
            model, _ = fit_svm(bundle, blocks[0][a], targets[a], classes, metadata, config['seed'])
            new = probabilities(model, normalized_features([blocks[0][b]]).double().numpy(), len(classes))
            coverage[b] += 1
            old_correct = int((baseline[b].argmax(1) == targets[b]).sum())
            new_correct = int((((retained_oof[b]+new)/member_count).argmax(1) == targets[b]).sum())
            reports.append({'fold': fold['fold'], 'examples': int(b.sum()),
                            'e047_correct': old_correct, 'six_member_correct': new_correct})
        if not (coverage == 1).all():
            raise ValueError('Held-out fitting coverage differs')
        ids, targets, arrays = load_prediction_arrays([ref_path, svm_predictions], val, classes)
        reloaded = probabilities(bundle['classifier'], normalized_features([blocks[1]]).double().numpy(), len(classes))
        np.testing.assert_allclose(reloaded, arrays[1], rtol=0, atol=1e-12)
    if int((arrays[0].argmax(1) == targets).sum()) != 968:
        raise ValueError('E047 validation control differs')
    retained_validation = len(paths)*arrays[0]
    if replaced_index is not None:
        member_proof_path = mp.parent/'full-image-recheck/verification.json'
        archive = mp.parent/'full-image-recheck/member_probabilities.npz'
        member_proof = json.loads(member_proof_path.read_text())
        hashes[str(archive)] = member_proof['member_probabilities_sha256']
        check_hashes({str(archive): hashes[str(archive)]})
        with np.load(archive) as pack:
            if (pack['ids'].tolist() != ids or pack['classes'].tolist() != classes or
                    pack['checkpoint_sha256'].tolist() != [member['checkpoint_sha256'] for member in manifest['members']]):
                raise ValueError('E047 image-verified archive membership differs')
            np.testing.assert_allclose(pack['probabilities'].mean(0), arrays[0], atol=1e-7, rtol=0)
            retained_validation = np.delete(pack['probabilities'], replaced_index, axis=0).sum(0)
    scores = (retained_validation+arrays[1])/member_count
    metrics = save_validation(output, ids, targets, scores, classes)
    old, new = (pd.read_csv(p, dtype={'id': str}) for p in [ref_path, output/'val_predictions.csv'])
    net = sum(f['six_member_correct']-f['e047_correct'] for f in reports)
    wins = sum(f['six_member_correct'] > f['e047_correct'] for f in reports)
    result = {**metrics, 'paired_vs_e047': paired_comparison(old, new), 'fitting_folds': reports,
              'fitting_net': net, 'fitting_wins': wins, 'gate_met': net > 0 and wins >= 2 and
              metrics['correct'] >= minimum_correct}
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    write_json(output/'metrics.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vit-replacement', action='store_true')
    options = parser.parse_args()
    if options.vit_replacement:
        run_id, svm_run = 'E056-vit-large-replacement-v1', 'E055-vit-large-svm-v1'
        config_path, replaced, minimum = 'configs/vit_large_svm.yaml', 'vit_augreg', 978
    else:
        run_id, svm_run = 'E053-large-six-member-equal-v1', 'E052-convnextv2-large-svm-v1'
        config_path, replaced, minimum = 'configs/convnextv2_large_svm.yaml', None, 973
    config = load_config(repo_path(config_path))
    torch.set_num_threads(config['cpu_threads'])
    output, provenance = reserve_run(run_id)
    row = result_row(run_id, 'Codex', provenance, 'equal_voting_large_features',
                     'E047 and ' + svm_run, config['decision_id'])
    row.update(hypothesis='Large encoder adds complementary predictions', reference_run='E047-five-model-category-v1-equal')
    started = time.perf_counter()
    try:
        snapshot_sources(output)
        write_json(output/'config.json', {**config, 'new_weight': 1/(5 if replaced else 6),
                   'replaced_member': replaced, 'minimum_validation_correct': minimum})
        metrics = compare(output, config, repo_path('outputs')/svm_run, replaced, minimum)
        row.update(status='completed', val_accuracy=metrics['val_accuracy'], val_examples=metrics['val_examples'])
        print(json.dumps(metrics), flush=True)
    except Exception:
        (output/'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        row['train_minutes'] = (time.perf_counter()-started)/60
        append_result(row)


if __name__ == '__main__':
    main()
