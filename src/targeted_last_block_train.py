"""Fit and measure the targeted ConvNeXt adaptation on the shared folds."""

import argparse
import copy
import itertools
import json
import time
import traceback

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .common import load_config, repo_path, sha256, write_json
from .dataset import SceneDataset, load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .final_refit import check_hashes
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import load_component
from .regularization import paired_comparison
from .seven_member_vote import read
from .targeted_last_block import (ARCHIVE, BATCH, CACHE, CONTROL, MODEL, PAIRS, RUN_ID, THREADS, deadline_guard,
                                  fitting_control, groups_and_pairs, load_source, pair_routes, parse_deadline, split_last_block)
from .timm_models import state_digest
from .train import append_result
from .uncertainty_vote import MEMBERS
from .venue_specialist import PAIR_RUN_ID as REFERENCE


WARMUP_EPOCHS = 20
EPOCHS = 5
BLENDS = (0.50, 0.75)
FITTING_GAIN = 3
VALIDATION_GAIN = 2
MIXUP_RUN_ID = 'E097-targeted-last-block-mixup-v1'


def specialist_loss(logits, labels, groups):
    same_group = groups[labels, None] == groups[None, :]
    local = logits.masked_fill(~same_group, -torch.inf)
    return 0.85*F.cross_entropy(local, labels)+0.15*F.cross_entropy(logits, labels)


def pooled(encoder, block, batch):
    return encoder.forward_head(encoder.norm_pre(block(batch)))


def warm_head(features, labels, groups, seed):
    torch.manual_seed(seed)
    head = nn.Linear(features.shape[1], len(groups))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.01)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(WARMUP_EPOCHS):
        for batch in torch.randperm(len(labels), generator=generator).split(64):
            optimizer.zero_grad(set_to_none=True)
            specialist_loss(head(features[batch]), labels[batch], groups).backward()
            optimizer.step()
    return head.eval()


def adapt(encoder, block, head, values, labels, groups, deadline, seed, name, mixup=False):
    block.train().requires_grad_(True)
    head.train()
    optimizer = torch.optim.AdamW([{'params': block.parameters(), 'lr': 1e-5},
                                    {'params': head.parameters(), 'lr': 2e-4}], weight_decay=0.01)
    generator = torch.Generator().manual_seed(seed)
    coefficients = np.random.default_rng(seed)
    for epoch in range(EPOCHS):
        total = 0.
        for batch in torch.randperm(len(labels), generator=generator).split(BATCH):
            deadline_guard(deadline)
            optimizer.zero_grad(set_to_none=True)
            targets = labels[batch]
            features = values[batch]
            if mixup:
                matched = torch.arange(len(batch))
                batch_groups = groups[targets]
                for group in batch_groups.unique():
                    rows = torch.nonzero(batch_groups == group, as_tuple=True)[0]
                    matched[rows] = rows[torch.randperm(len(rows), generator=generator)]
                weight = float(coefficients.beta(0.4, 0.4))
                mixed = weight*features+(1-weight)*features[matched]
                logits = head(pooled(encoder, block, mixed))
                loss = weight*specialist_loss(logits, targets, groups)+(1-weight)*specialist_loss(logits, targets[matched], groups)
            else:
                logits = head(pooled(encoder, block, features))
                loss = specialist_loss(logits, targets, groups)
            if not torch.isfinite(loss):
                raise ValueError('Specialist adaptation produced a non-finite loss')
            loss.backward()
            optimizer.step()
            total += loss.item()*len(batch)
        print(f'{name}, epoch {epoch+1}/{EPOCHS}, training loss {total/len(labels):.5f}', flush=True)
    block.eval().requires_grad_(False)
    head.eval()


def blend(scores, logits, routing, pairs, labels, weight):
    result = scores.copy()
    label_map = {label: index for index, label in enumerate(labels)}
    for index, pair in enumerate(pairs):
        mask = routing == index
        specialist = logits[mask][:, [label_map[item] for item in pair]]
        novel = torch.softmax(torch.from_numpy(specialist), dim=1).numpy()
        baseline = scores[np.ix_(mask, pair)]
        result[np.ix_(mask, pair)] = (1-weight)*baseline + weight*baseline.sum(1, keepdims=True)*novel
    return result


def choose(control, oof, routing, pairs, classes, targets, folds):
    before = control.argmax(1)
    candidates = []
    for kind, weight in itertools.product(oof, BLENDS):
        scores = blend(control, oof[kind], routing, pairs, classes, weight)
        predicted = scores.argmax(1)
        gains_by_row = (predicted == targets).astype(int)-(before == targets)
        fold_gains = [int(gains_by_row[folds == fold].sum()) for fold in np.unique(folds)]
        candidates.append({'kind': kind, 'blend': weight, 'correct_gain': sum(fold_gains), 'fold_gains': fold_gains,
                           'positive_folds': sum(value > 0 for value in fold_gains), 'changed': int((predicted != before).sum()),
                           'fixed': int((gains_by_row == 1).sum()), 'regressed': int((gains_by_row == -1).sum())})
    candidates.sort(key=lambda row: (-row['correct_gain'], row['changed'], row['blend'], row['kind'] != 'frozen'))
    selected = next((row for row in candidates if row['correct_gain'] >= FITTING_GAIN and row['positive_folds'] >= 2), None)
    return {'selected': selected, 'candidates': candidates, 'fitting_routed': int((routing >= 0).sum())}


@torch.inference_mode()
def cached_scores(encoder, block, head, activations):
    if not len(activations):
        return np.empty((0, head.out_features))
    return torch.cat([head(pooled(encoder, block, batch)) for batch in activations.split(BATCH)]).numpy()


@torch.inference_mode()
def image_scores(model, head, transform, records, data, classes, deadline):
    if records.empty:
        return np.empty((0, head.out_features))
    outputs, identifiers = [], []
    loader = DataLoader(SceneDataset(records, data/'images', classes, transform), batch_size=4, num_workers=0)
    for images, _, ids in loader:
        deadline_guard(deadline)
        outputs.append(head(model.encoder(images)))
        identifiers.extend(ids)
    if identifiers != records.id.tolist():
        raise ValueError('Specialist image order differs from the requested rows')
    return torch.cat(outputs).numpy()


def evaluate(output, deadline, mixup=False):
    root, data = repo_path('outputs'), repo_path('data')
    fit, val, classes, metadata = load_training_records(data, repo_path('splits'))
    labels, pairs, groups = groups_and_pairs(classes)
    control, true, folds = fitting_control(fit, classes)
    routed = pair_routes(control, pairs)
    train_mask = np.isin(true, labels)
    indices = np.flatnonzero(train_mask | (routed >= 0))
    label_map = np.full(len(classes), -1)
    label_map[labels] = np.arange(len(labels))
    path = root/CACHE/'fitting_activations.pt'
    cache = torch.load(path, weights_only=True, map_location='cpu')
    digest = read(root/CACHE/'completion.json')['sha256']
    model, transform, source_digest = load_source(classes, metadata)
    hashes = {str(path): digest, str(repo_path(MODEL)): source_digest, str(repo_path(ARCHIVE)): cache['probability_archive_sha256']}
    check_hashes(hashes)
    if (cache['classes'] != classes or cache['split_metadata'] != metadata or cache['checkpoint_sha256'] != source_digest or
            cache['indices'] != indices.tolist() or cache['ids'] != fit.id.iloc[indices].tolist()):
        raise ValueError('The activation cache does not match this fitting split and source')
    values = cache['features']
    model_prefix, block = split_last_block(model)
    prefix_hash = state_digest(model_prefix)
    initial_state = copy.deepcopy(block.state_dict())
    original_block = state_digest(block)
    spec = load_config(repo_path(MEMBERS[0][0]))['component']
    _, (global_fit, _), component_hashes = load_component(spec, fit, val, classes, metadata)
    if component_hashes.get(str(repo_path(MODEL))) != source_digest:
        raise ValueError('Cached global features differ from the model')
    hashes.update(component_hashes)
    with torch.no_grad():
        torch.testing.assert_close(pooled(model.encoder, block, values[:4]), global_fit[indices[:4]], rtol=1e-5, atol=1e-5)
    variants = ('adapted',) if mixup else ('frozen', 'adapted')
    oof = {kind: np.zeros((len(fit), len(labels))) for kind in variants}
    for fold in np.unique(folds):
        train = train_mask & (folds != fold)
        cached_train = train[indices]
        predict = (folds == fold) & (routed >= 0)
        block.load_state_dict(initial_state)
        local = torch.from_numpy(label_map[true[train]])
        head = warm_head(global_fit[train], local, groups, 42+int(fold))
        if 'frozen' in oof:
            with torch.inference_mode():
                oof['frozen'][predict] = head(global_fit[predict]).numpy()
        adapt(model.encoder, block, head, values[cached_train], local, groups, deadline, 42+int(fold), f'Fold {fold}', mixup)
        oof['adapted'][predict] = cached_scores(model.encoder, block, head, values[predict[indices]])
    selection = choose(control, oof, routed, pairs, labels, true, folds)
    write_json(output/'selection.json', selection)
    np.savez_compressed(output/'specialist_oof_logits.npz', ids=np.asarray(fit.id.tolist(), dtype=str),
                        **oof, routes=routed, folds=folds, labels=np.asarray(labels))
    print(json.dumps(selection), flush=True)

    paths = [root/run/'val_predictions.csv' for run in (CONTROL, REFERENCE)]
    ids, targets, (control, incumbent) = load_prediction_arrays(paths, val, classes)
    baseline = read(root/REFERENCE/'metrics.json')['correct']
    if int((incumbent.argmax(1) == targets).sum()) != baseline:
        raise ValueError('The validation incumbent differs from E077')
    selected = selection['selected']
    candidate, evaluated = incumbent, 0
    if selected is not None:
        block.load_state_dict(initial_state)
        local = torch.from_numpy(label_map[true[train_mask]])
        head = warm_head(global_fit[train_mask], local, groups, 42)
        if selected['kind'] == 'adapted':
            adapt(model.encoder, block, head, values[train_mask[indices]], local, groups, deadline, 42, 'All fitting rows', mixup)
        routes = pair_routes(control, pairs)
        mask = routes >= 0
        logits = np.zeros((len(val), len(labels)))
        logits[mask] = image_scores(model, head, transform, val.loc[mask], data, classes, deadline)
        candidate = blend(incumbent, logits, routes, pairs, labels, selected['blend'])
        evaluated = int(mask.sum())
        torch.save({'source_checkpoint_sha256': source_digest, 'variant': selected['kind'], 'last_block': block.state_dict(),
                    'head': head.state_dict(), 'label_ids': labels, 'classes': classes, 'split_metadata': metadata},
                   output/'specialist.pt')
    if state_digest(model_prefix) != prefix_hash:
        raise ValueError('The frozen prefix changed during adaptation')
    if selected is not None and (state_digest(block) != original_block) != (selected['kind'] == 'adapted'):
        raise ValueError('The last block state does not match the selected variant')
    metrics = save_validation(output, ids, targets, candidate, classes)
    paired = paired_comparison(pd.read_csv(paths[1], dtype={'id': str}), pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    hashes.update({str(path): sha256(path) for path in paths})
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    return {**metrics, 'baseline_correct': baseline, 'selected': selected, 'correct_gain': paired['net_correct'],
            'validation_routed': evaluated, 'paired': paired, 'fitting_labeled_rows': int(train_mask.sum()),
            'prefix_unchanged': True, 'gate_met': selected is not None and paired['net_correct'] >= VALIDATION_GAIN}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deadline-utc', required=True)
    parser.add_argument('--mixup', action='store_true')
    args = parser.parse_args()
    deadline = parse_deadline(args.deadline_utc)
    run_id, decision = (MIXUP_RUN_ID, 'D-E097') if args.mixup else (RUN_ID, 'D-E096')
    started = time.perf_counter()
    output, provenance = reserve_run(run_id)
    row = result_row(run_id, 'Codex', provenance, 'targeted_convnext_last_block', MODEL, decision)
    row.update(reference_run=REFERENCE, hypothesis='Local feature adaptation resolves recurring scene confusions')
    completion = {'status': 'failed'}
    try:
        torch.set_num_threads(THREADS)
        snapshot_sources(output)
        write_json(output/'config.json', {'reference': REFERENCE, 'pairs': PAIRS, 'epochs': EPOCHS, 'warmup_epochs': WARMUP_EPOCHS,
                   'deadline_utc': deadline.isoformat(), 'blends': BLENDS, 'fitting_gain': FITTING_GAIN,
                   'validation_gain': VALIDATION_GAIN, 'mixup_beta': [0.4, 0.4] if args.mixup else None})
        metrics = evaluate(output, deadline, args.mixup)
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
