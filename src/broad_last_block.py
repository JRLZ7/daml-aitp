"""Measure one broader class-balanced last-block adaptation within a deadline."""

import argparse
import json
import time
import traceback

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .common import load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .final_refit import check_hashes
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import load_component
from .regularization import paired_comparison
from .selective_flip import gap
from .seven_member_vote import read
from .targeted_last_block import BATCH, CACHE, CONTROL, MODEL, THREADS, activations_for, deadline_guard, load_source, parse_deadline, split_last_block
from .targeted_last_block_train import image_scores, pooled, warm_head
from .timm_models import state_digest
from .train import append_result
from .uncertainty_vote import MEMBERS
from .venue_specialist import LABELS, PAIR_RUN_ID as REFERENCE, route


RUN_ID = 'E098-broad-last-block-adaptation-v1'
ROWS_PER_CLASS = 40
EPOCHS = 3
MARGIN = 0.25
MEMBER_SHARE = 0.50
VALIDATION_GAIN = 2


def select_training(targets, existing, classes):
    rng = np.random.default_rng(42)
    indices = []
    for label in range(classes):
        known = existing[targets[existing] == label]
        pool = known if len(known) >= ROWS_PER_CLASS else np.flatnonzero(targets == label)
        if len(pool) < ROWS_PER_CLASS:
            raise ValueError('Not enough fitting examples for the fixed class-balanced sample')
        indices.extend(rng.choice(pool, size=ROWS_PER_CLASS, replace=False).tolist())
    return np.sort(indices)


def fine_tune(model, block, head, values, targets, teacher, deadline):
    rng = np.random.default_rng(42)
    generator = torch.Generator().manual_seed(42)
    head.train()
    block.train().requires_grad_(True)
    optimizer = torch.optim.AdamW([{'params': block.parameters(), 'lr': 1e-5},
                                    {'params': head.parameters(), 'lr': 2e-4}], weight_decay=0.01)
    labels = 0.75*F.one_hot(targets, head.out_features).float()+0.25*teacher
    for epoch in range(EPOCHS):
        total = 0.
        for rows in torch.randperm(len(targets), generator=generator).split(BATCH):
            deadline_guard(deadline)
            order = torch.randperm(len(rows), generator=generator)
            coefficient = float(rng.beta(0.4, 0.4))
            batch = values[rows]
            mixed = coefficient*batch + (1-coefficient)*batch[order]
            soft_targets = coefficient*labels[rows] + (1-coefficient)*labels[rows[order]]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(pooled(model.encoder, block, mixed)), soft_targets)
            if not torch.isfinite(loss):
                raise ValueError('Broader adaptation produced a non-finite loss')
            loss.backward()
            optimizer.step()
            total += loss.item()*len(rows)
        print(f'Broad adaptation, epoch {epoch+1}/{EPOCHS}, training loss {total/len(targets):.5f}', flush=True)
    head.eval()
    block.eval().requires_grad_(False)


def replace_share(incumbent, absolute_center, alternative, weights, active):
    scores = incumbent.copy()
    scores[active] += (MEMBER_SHARE*weights[active, None])*(alternative-absolute_center[active])
    return scores


def evaluate(output, deadline):
    root, data = repo_path('outputs'), repo_path('data')
    fit, val, classes, metadata = load_training_records(data, repo_path('splits'))
    targets = np.asarray([classes.index(label) for label in fit.label])
    model, transform, checkpoint_hash = load_source(classes, metadata)
    prefix, block = split_last_block(model)
    prefix_hash, block_hash = state_digest(prefix), state_digest(block)
    spec = load_config(repo_path(MEMBERS[0][0]))['component']
    _, (global_fit, global_val), hashes = load_component(spec, fit, val, classes, metadata)
    if hashes.get(str(repo_path(MODEL))) != checkpoint_hash:
        raise ValueError('Original pooled features do not match the frozen checkpoint')
    cache_path = root/CACHE/'fitting_activations.pt'
    hashes[str(cache_path)] = read(root/CACHE/'completion.json')['sha256']
    check_hashes(hashes)
    cached = torch.load(cache_path, weights_only=True, map_location='cpu')
    existing = np.asarray(cached['indices'])
    if (cached['classes'] != classes or cached['split_metadata'] != metadata or
            cached['checkpoint_sha256'] != checkpoint_hash or cached['ids'] != fit.id.iloc[existing].tolist()):
        raise ValueError('The reused targeted cache differs from the fitting split')
    sampled = select_training(targets, existing, len(classes))
    reused = np.isin(sampled, existing)
    write_json(output/'fitting_membership.json', {'ids': fit.id.iloc[sampled].tolist(),
               'new_images': int((~reused).sum()), 'reused_images': int(reused.sum())})
    inputs = torch.empty((len(sampled), *cached['features'].shape[1:]), dtype=cached['features'].dtype)
    inputs[reused] = cached['features'][np.searchsorted(existing, sampled[reused])]
    del cached
    missing, _ = activations_for(prefix, transform, fit.iloc[sampled[~reused]], data, classes, deadline)
    inputs[~reused] = missing
    del missing
    print(f'Cached {len(inputs)} class-balanced fitting activations including {int(reused.sum())} reused images', flush=True)

    warm = warm_head(global_fit, torch.from_numpy(targets), torch.zeros(len(classes), dtype=torch.long), 42)
    with torch.no_grad():
        teacher = warm(global_fit[sampled]).softmax(1)
        frozen_scores = warm(global_val).softmax(1).numpy()
    fine_tune(model, block, warm, inputs, torch.from_numpy(targets[sampled]), teacher, deadline)
    del inputs
    if state_digest(prefix) != prefix_hash or state_digest(block) == block_hash:
        raise ValueError('The adaptation did not preserve the frozen prefix or update the final block')

    paths = [root/run/'val_predictions.csv' for run in (CONTROL, REFERENCE, 'E053-large-six-member-equal-v1', MEMBERS[0][1])]
    ids, val_targets, (control, incumbent, six, convnext) = load_prediction_arrays(paths, val, classes)
    baseline = read(root/REFERENCE/'metrics.json')['correct']
    if int((incumbent.argmax(1) == val_targets).sum()) != baseline:
        raise ValueError('Validation baseline differs from E077')
    active = (gap(control) <= MARGIN) & ~route(control, np.asarray([classes.index(label) for label in LABELS]), None)
    control_rule = read(root/CONTROL/'selection.json')['selected']
    weights = (1-np.where(gap(six) <= control_rule['margin'], control_rule['weight'], 1/7))/6
    frozen_mix = replace_share(incumbent, convnext, frozen_scores[active], weights, active)
    novel = torch.softmax(torch.from_numpy(image_scores(model, warm, transform, val.loc[active], data, classes, deadline)), dim=1).numpy()
    scores = replace_share(incumbent, convnext, novel, weights, active)
    frozen_correct = int((frozen_mix.argmax(1) == val_targets).sum())
    metrics = save_validation(output, ids, val_targets, scores, classes)
    paired = paired_comparison(pd.read_csv(paths[1], dtype={'id': str}), pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    gain = paired['net_correct']
    gate = gain >= VALIDATION_GAIN and metrics['correct'] > frozen_correct
    if gate:
        torch.save({'head': warm.state_dict(), 'last_block': block.state_dict(), 'source_checkpoint_sha256': checkpoint_hash,
                    'classes': classes, 'split_metadata': metadata}, output/'adaptation.pt')
    hashes.update({str(path): sha256(path) for path in paths})
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    return {**metrics, 'baseline_correct': baseline, 'correct_gain': gain, 'matched_frozen_correct': frozen_correct,
            'validation_routed': int(active.sum()), 'paired': paired, 'prefix_unchanged': True, 'gate_met': gate}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deadline-utc', required=True)
    deadline = parse_deadline(parser.parse_args().deadline_utc)
    started = time.perf_counter()
    output, provenance = reserve_run(RUN_ID)
    row = result_row(RUN_ID, 'Codex', provenance, 'broad_convnext_last_block', MODEL, 'D-E098')
    row.update(reference_run=REFERENCE, hypothesis='Class-balanced global adaptation helps non-venue close calls')
    completion = {'status': 'failed'}
    try:
        torch.set_num_threads(THREADS)
        snapshot_sources(output)
        write_json(output/'config.json', {'reference': REFERENCE, 'rows_per_class': ROWS_PER_CLASS, 'epochs': EPOCHS,
                   'deadline_utc': deadline.isoformat(), 'margin': MARGIN, 'member_share': MEMBER_SHARE, 'validation_gain': VALIDATION_GAIN})
        metrics = evaluate(output, deadline)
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
