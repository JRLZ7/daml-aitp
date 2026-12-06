"""Export an already validated ConvNeXt last-block adaptation as a new CSV."""

import argparse
import json
import time
import traceback

import numpy as np
import pandas as pd
import torch
from torch import nn

from .broad_last_block import MARGIN, RUN_ID as BROAD_RUN, replace_share
from .common import repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .final_refit import check_hashes, check_probabilities
from .finetune import reserve_run, result_row, snapshot_sources
from .member_pooling import base_weights
from .selective_flip import gap
from .seven_member_vote import read
from .targeted_last_block import CONTROL, MODEL, RUN_ID as DIRECT_RUN, THREADS, groups_and_pairs, load_source, pair_routes, parse_deadline, split_last_block
from .targeted_last_block_train import MIXUP_RUN_ID, blend, image_scores
from .train import append_result
from .uncertainty_vote import EXPORT_ID as E062_EXPORT, MEMBERS
from .venue_specialist import LABELS, PAIR_RUN_ID as VENUE_VALIDATION, route
from .venue_submission import RUN_ID as VENUE_EXPORT


RUN_ID = 'S012-last-block-adaptation-v1'
DESTINATION = 'submissions/final/E047_ConvNeXt_adapted_S012.csv'
SOURCE_RUNS = (DIRECT_RUN, MIXUP_RUN_ID, BROAD_RUN)


def verify_replay(root, development, model, head, transform, val, data, classes, labels, pairs, result, broad, prior, deadline):
    controls = [root/run/'val_predictions.csv' for run in (CONTROL, VENUE_VALIDATION, 'E053-large-six-member-equal-v1', MEMBERS[0][1])]
    _, _, (original, incumbent, six, convnext, expected) = load_prediction_arrays([*controls, development/'val_predictions.csv'], val, classes)
    if broad:
        venue = np.asarray([classes.index(label) for label in LABELS])
        eligible = (gap(original) <= MARGIN) & ~route(original, venue, None)
    else:
        routing = pair_routes(original, pairs)
        eligible = routing >= 0
    sample = np.flatnonzero(eligible)[:12]
    if not len(sample):
        raise ValueError('Validation replay has no routed examples')
    logits = image_scores(model, head, transform, val.iloc[sample], data, classes, deadline)
    if broad:
        maxvit = np.where(gap(six[sample]) <= prior['margin'], prior['weight'], 1/7)
        novel = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        replay = replace_share(incumbent[sample], convnext[sample], novel, (1-maxvit)/6, np.ones(len(sample), dtype=bool))
    else:
        replay = blend(incumbent[sample], logits, routing[sample], pairs, labels, result['selected']['blend'])
    np.testing.assert_allclose(replay, expected[sample], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(replay.argmax(1), expected[sample].argmax(1))
    return len(sample)


def export(output, source, deadline):
    root = repo_path('outputs')
    development = root/source
    result = read(development/'completion.json')
    if result['status'] != 'completed' or not result['gate_met']:
        raise ValueError('The selected run has not passed its validation gate')
    broad = source == BROAD_RUN
    state_file = development/('adaptation.pt' if broad else 'specialist.pt')
    state_hash = sha256(state_file)
    artifact = torch.load(state_file, map_location='cpu', weights_only=True)
    hashes = read(development/'input_sha256.json')
    hashes[str(state_file)] = state_hash
    previous = root/VENUE_EXPORT
    proof = read(previous/'verification.json')
    previous_csv = repo_path(proof['csv'])
    hashes.update(read(previous/'input_sha256.json'))
    hashes[str(previous_csv)] = proof['csv_sha256']
    s010 = read(root/E062_EXPORT/'verification.json')
    prior_csv = repo_path(s010['csv'])
    hashes[str(prior_csv)] = s010['csv_sha256']
    check_hashes(hashes)

    data = repo_path('data')
    fit, val, classes, metadata = load_training_records(data, repo_path('splits'))
    model, transform, source_digest = load_source(classes, metadata)
    if (artifact['source_checkpoint_sha256'] != source_digest or artifact['classes'] != classes or
            artifact['split_metadata'] != metadata):
        raise ValueError('Adaptation checkpoint does not match its frozen model or shared split')
    labels, pairs, _ = groups_and_pairs(classes)
    if not broad and artifact['label_ids'] != labels:
        raise ValueError('The specialist label order differs from the fixed pair routes')
    _, block = split_last_block(model)
    block.load_state_dict(artifact['last_block'], strict=True)
    head = nn.Linear(model.head.in_features, len(classes) if broad else len(labels))
    head.load_state_dict(artifact['head'], strict=True)
    head.eval()
    prior = read(root/CONTROL/'selection.json')['selected']
    replay_rows = verify_replay(root, development, model, head, transform, val, data, classes, labels, pairs,
                               result, broad, prior, deadline)

    test = pd.read_csv(data/'test.csv', dtype=str)
    sample = pd.read_csv(data/'sample_submission.csv', dtype=str)
    if (list(sample.columns) != ['id', 'label'] or len(test) != 1340 or not test.id.is_unique or
            not sample.id.is_unique or set(test.id) != set(sample.id) or set(test.id) & set(fit.id).union(val.id)):
        raise ValueError('Unexpected test and sample submission rows')
    with np.load(root/'S009-maxvit-xl-seven-member-v1'/'member_probabilities.npz', allow_pickle=False) as archive:
        if archive['ids'].tolist() != test.id.tolist() or archive['classes'].tolist() != classes:
            raise ValueError('Archived S009 scores have different IDs or classes')
        members = archive['probabilities']
    incumbent_path = previous/'test_probabilities.npz'
    hashes[str(incumbent_path)] = sha256(incumbent_path)
    with np.load(incumbent_path, allow_pickle=False) as archive:
        if archive['ids'].tolist() != test.id.tolist() or archive['classes'].tolist() != classes:
            raise ValueError('Archived S011 scores have different IDs or classes')
        incumbent = check_probabilities(archive['probabilities'], len(test), len(classes))

    def to_sample_order(scores):
        labels_by_id = pd.Series(np.asarray(classes)[scores.argmax(1)], index=test.id)
        return pd.DataFrame({'id': sample.id, 'label': sample.id.map(labels_by_id)})

    old = pd.read_csv(previous_csv, dtype=str)
    pd.testing.assert_frame_equal(old, to_sample_order(incumbent))
    fixed, weights = base_weights(members, prior)
    pd.testing.assert_frame_equal(pd.read_csv(prior_csv, dtype=str), to_sample_order(fixed))
    if broad:
        eligible = (gap(fixed) <= MARGIN) & ~route(fixed, np.asarray([classes.index(label) for label in LABELS]), None)
    else:
        pair = pair_routes(fixed, pairs)
        eligible = pair >= 0
    if not eligible.any():
        raise ValueError('No test rows meet the locked routing rule')
    source_hashes = {repo_path(path).resolve(): digest for path, digest in
                     read(root/'S009-maxvit-xl-seven-member-v1'/'input_sha256.json').items()}
    images = (data/'images').resolve()
    for relative in test.file_path[eligible]:
        image = (images/relative).resolve()
        if not image.is_relative_to(images):
            raise ValueError('Test image path escapes the course image directory')
        hashes[str(image)] = source_hashes[image]
    check_hashes(hashes)

    logits = image_scores(model, head, transform, test.loc[eligible], data, classes, deadline)
    if broad:
        novel = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        predictions = replace_share(incumbent, members[5], novel, weights[:, 5], eligible)
    else:
        values = np.zeros((len(test), len(labels)))
        values[eligible] = logits
        predictions = blend(incumbent, values, pair, pairs, labels, result['selected']['blend'])
    predictions = check_probabilities(predictions, len(test), len(classes))
    np.testing.assert_array_equal(predictions[~eligible], incumbent[~eligible])
    candidate = to_sample_order(predictions)
    differences = int((candidate.label != old.label).sum())
    if differences == 0 or not candidate.label.isin(classes).all():
        raise ValueError('The candidate produces no valid changes to the incumbent submission')
    path = repo_path(DESTINATION)
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    np.savez_compressed(output/'test_probabilities.npz', probabilities=predictions,
                        classes=np.asarray(classes, dtype=str), ids=test.id.to_numpy(dtype=str), routed=eligible)
    candidate.to_csv(path, index=False, mode='x')
    pd.testing.assert_frame_equal(pd.read_csv(path, dtype=str), candidate)
    return {'csv': DESTINATION, 'csv_sha256': sha256(path), 'source_run': source, 'rows': len(candidate),
            'routed': int(eligible.sum()), 'changed_vs_s011': differences, 's011_sha256': sha256(previous_csv),
            's010_sha256': sha256(prior_csv), 'validation_replay_rows': replay_rows, 'test_accuracy': None, 'uploaded': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', choices=SOURCE_RUNS, required=True)
    parser.add_argument('--deadline-utc', required=True)
    args = parser.parse_args()
    deadline = parse_deadline(args.deadline_utc)
    started = time.perf_counter()
    output, provenance = reserve_run(RUN_ID)
    row = result_row(RUN_ID, 'Codex', provenance, 'convnext_last_block_export', MODEL, 'D-S012')
    row.update(reference_run=args.source_run, hypothesis='A validated last-block adaptation improves the official result')
    completion = {'status': 'failed'}
    try:
        torch.set_num_threads(THREADS)
        snapshot_sources(output)
        write_json(output/'config.json', {'reference': args.source_run, 'destination': DESTINATION, 'deadline_utc': deadline.isoformat()})
        proof = export(output, args.source_run, deadline)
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
