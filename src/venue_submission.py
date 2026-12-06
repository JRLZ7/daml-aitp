"""Export the frozen E077 venue-pair rule as a separate test comparison."""

import itertools
import json
import time
import traceback

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from torch.utils.data import DataLoader

from .common import load_config, repo_path, sha256, write_json
from .dataset import SceneDataset, load_training_records
from .ensemble import load_prediction_arrays
from .final_refit import check_hashes, check_probabilities, full_training
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import load_component, normalized_features
from .kernel_fusion import VIT_CONFIG
from .member_pooling import base_weights
from .seven_member_vote import read
from .timm_models import restore
from .train import append_result, extract_features
from .uncertainty_vote import EXPORT_ID as BASE_EXPORT, MEMBERS, RUN_ID as BASE_VALIDATION
from .venue_specialist import LABELS, PAIR_RUN_ID, apply_pairs, route, train_specialist


RUN_ID = 'S011-venue-pair-comparison-v1'
DESTINATION = 'submissions/final/E047_MaxViT_XL_venue_S011.csv'


def center_features(checkpoint, records, image_root, classes):
    model, transform, _ = restore(checkpoint, torch.device('cpu'))
    dataset = SceneDataset(records, image_root, classes, transform)
    features, _, ids = extract_features(model.encoder, DataLoader(dataset, batch_size=4, num_workers=0),
                                        torch.device('cpu'), 'Venue features')
    if ids != records['id'].tolist():
        raise ValueError('Venue test feature order differs')
    return features


def export(output):
    development = repo_path('outputs')/PAIR_RUN_ID
    result = read(development/'completion.json')
    selected = read(development/'selection.json')['selected']
    if (selected is None or result['status'] != 'completed' or result['selected'] != selected or
            result['correct_gain'] <= 0 or result['paired']['regressed'] or selected['positive_folds'] < 2):
        raise ValueError('Expected the validated E077 comparison rule')
    hashes = read(development/'input_sha256.json')
    prior = repo_path('outputs')/BASE_EXPORT
    base_proof = read(prior/'verification.json')
    prior_csv = repo_path(base_proof['csv'])
    hashes.update(read(prior/'input_sha256.json'))
    hashes[str(prior_csv)] = base_proof['csv_sha256']
    check_hashes(hashes)
    config = load_config(repo_path('configs/e047_final_refit.yaml'))
    data = repo_path(config['data_directory'])
    fit, val, classes, metadata = load_training_records(data, repo_path(config['split_directory']))
    records = pd.read_csv(data/'test.csv', dtype=str)
    sample = pd.read_csv(data/'sample_submission.csv', dtype=str)
    if (list(sample.columns) != ['id', 'label'] or len(records) != 1340 or not records.id.is_unique or
            not sample.id.is_unique or set(records.id) != set(sample.id)):
        raise ValueError('The test manifest or sample submission order differs')
    labeled, targets = full_training(fit, val, classes, set(records.id))
    label_ids = np.sort([classes.index(label) for label in LABELS])
    pairs = [np.asarray(pair) for pair in itertools.combinations(label_ids, 2)]
    order = pd.Index(records.id)

    def sample_labels(scores):
        mapped = pd.Series(np.asarray(classes)[scores.argmax(1)], index=order)
        return pd.DataFrame({'id': sample.id, 'label': sample.id.map(mapped)})

    source = repo_path('outputs/S009-maxvit-xl-seven-member-v1')
    with np.load(source/'member_probabilities.npz', allow_pickle=False) as archive:
        if archive['ids'].tolist() != records.id.tolist() or archive['classes'].tolist() != classes:
            raise ValueError('Archived test vote order differs')
        members = archive['probabilities']
    if members.shape != (7, len(records), len(classes)):
        raise ValueError('Unexpected number of member votes')
    for member in members:
        check_probabilities(member, len(records), len(classes))
    control_rule = read(repo_path('outputs')/BASE_VALIDATION/'selection.json')['selected']
    fixed = base_weights(members, control_rule)[0]
    prior_labels = pd.read_csv(prior_csv, dtype=str)
    pd.testing.assert_frame_equal(sample_labels(fixed), prior_labels)
    chosen = route(fixed, label_ids, None)
    test_records = records.loc[chosen]
    if test_records.empty:
        raise ValueError('The test set has no routed venue decisions')
    source_hashes = {repo_path(path).resolve(): digest for path, digest in read(source/'input_sha256.json').items()}
    image_root = (data/'images').resolve()
    for relative in test_records['file_path']:
        path = (image_root/relative).resolve()
        if not path.is_relative_to(image_root):
            raise ValueError('Routed test image escapes the course image directory')
        hashes[str(path)] = source_hashes[path]
    check_hashes(hashes)

    validation_path = repo_path('outputs')/BASE_VALIDATION/'val_predictions.csv'
    _, _, (validation_control,) = load_prediction_arrays([validation_path], val, classes)
    indices = np.flatnonzero(route(validation_control, label_ids, None))[:6]
    fit_blocks, test_blocks, replay_differences = [], [], []
    training_rows = np.isin(targets, label_ids)
    configurations = [path for path, _ in MEMBERS] + [VIT_CONFIG]
    for path in configurations:
        spec = load_config(repo_path(path))['component']
        checkpoint, (training, validation), inputs = load_component(spec, fit, val, classes, metadata)
        if any(hashes.get(file) != digest for file, digest in inputs.items()):
            raise ValueError('Specialist encoder differs from E077')
        fresh = center_features(checkpoint, val.iloc[indices], image_root, classes)
        cached = validation[indices]
        np.testing.assert_allclose(fresh.numpy(), cached.numpy(), atol=1e-4, rtol=1e-5)
        replay_differences.append(float((fresh-cached).abs().max()))
        fit_blocks.append(torch.cat([training, validation])[training_rows])
        test_blocks.append(center_features(checkpoint, test_records, image_root, classes))

    training = normalized_features(fit_blocks).numpy()
    test = normalized_features(test_blocks).numpy()
    pair_predictions = []
    for ids in pairs:
        head = train_specialist(training, targets[training_rows], ids)
        model_path = output/('pair_'+'_'.join(str(index) for index in ids)+'.joblib')
        joblib.dump(head, model_path)
        novel = joblib.load(model_path).predict_proba(test)
        np.testing.assert_array_equal(novel, head.predict_proba(test))
        probabilities = np.zeros((len(records), len(ids)), dtype=float)
        probabilities[chosen] = novel
        pair_predictions.append((ids, probabilities))
    scores = apply_pairs(fixed, pair_predictions, selected['weight'])
    check_probabilities(scores, len(records), len(classes))
    np.testing.assert_array_equal(scores[~chosen], fixed[~chosen])
    export_labels = sample_labels(scores)
    changed = int((export_labels.label != prior_labels.label).sum())
    if changed == 0 or not export_labels.label.isin(classes).all():
        raise ValueError('The venue comparison has no valid label changes')
    path = repo_path(DESTINATION)
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    write_json(output/'specialist_fitting.json', {'ids': labeled.id[training_rows].tolist(), 'classes': list(LABELS),
                                                'class_counts': labeled.label[training_rows].value_counts().to_dict()})
    np.savez_compressed(output/'test_probabilities.npz', probabilities=scores,
                        classes=np.asarray(classes, dtype=str), ids=records.id.to_numpy(dtype=str), routed=chosen)
    export_labels.to_csv(path, index=False, mode='x')
    pd.testing.assert_frame_equal(pd.read_csv(path, dtype=str), export_labels)
    return {'csv': DESTINATION, 'csv_sha256': sha256(path), 'rows': len(export_labels), 'routed': int(chosen.sum()),
            'changed_vs_s010': changed, 's010_sha256': sha256(prior_csv), 'weight': selected['weight'],
            'validation_replay_rows': len(indices), 'feature_replay_max_abs_diff': replay_differences,
            'specialist_fitting_rows': int(training_rows.sum()), 'test_accuracy': None, 'uploaded': False}


def main():
    started = time.perf_counter()
    output, provenance = reserve_run(RUN_ID)
    row = result_row(RUN_ID, 'Codex', provenance, 'venue_pair_comparison_export', PAIR_RUN_ID, 'D-S011')
    row.update(hypothesis='The pair-specific venue rule improves S010 on test', reference_run=PAIR_RUN_ID)
    completion = {'status': 'failed'}
    try:
        torch.set_num_threads(4)
        snapshot_sources(output)
        write_json(output/'config.json', {'reference': PAIR_RUN_ID, 'source': BASE_EXPORT,
                   'comparison_only': True, 'destination': DESTINATION})
        with threadpool_limits(limits=4):
            proof = export(output)
        write_json(output/'verification.json', proof)
        row['status'] = 'completed'
        completion = {'status': 'completed', **proof}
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
