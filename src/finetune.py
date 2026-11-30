"""Run the predeclared E002 low-rate continuation and its head-only control."""
import argparse
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
import time

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .common import ROOT, git_state, seed_everything, sha256, write_json
from .dataset import SceneDataset, load_training_records
from .evaluate import predict_probabilities, save_validation
from .models import load_checkpoint
from .regularization import paired_comparison

PARENT = ROOT / 'outputs/E001-windows-20261121-152744'
PARENT_HASH = 'c47c5147165633bd63ddb519389e5bf3b13ece30bc0d77a7c35e5909827e7209'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(42, 43), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    seed_everything(args.seed)
    torch.set_num_threads(4)
    parent_path = PARENT / 'best.pt'
    if sha256(parent_path) != PARENT_HASH:
        raise ValueError('Incorrect E001 starting checkpoint')
    model, transform, parent = load_checkpoint(parent_path, 'cpu')
    fit, val, classes, metadata = load_training_records(ROOT / 'data/raw', ROOT / 'splits')
    if parent['split_metadata'] != metadata or parent['classes'] != classes:
        raise ValueError('Parent split or class mapping changed')
    cache = torch.load(PARENT / 'features.pt', weights_only=True, map_location='cpu')
    features, labels, ids = cache['batches']['train']
    if (cache['split_metadata'] != metadata or cache['classes'] != classes or
            ids != fit.id.tolist() or [classes[i] for i in labels.tolist()] != fit.label.tolist() or
            cache['source']['sha256'] != parent['pretrained_source']['sha256']):
        raise ValueError('E001 feature cache provenance or row alignment changed')
    index = {key: i for i, key in enumerate(ids)}
    image_root = ROOT / 'data/raw/images'
    train_loader = DataLoader(SceneDataset(fit, image_root, classes, transform), batch_size=32,
                              shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(SceneDataset(val, image_root, classes, transform), batch_size=32)
    model.requires_grad_(False).eval()
    model.encoder.layer4.requires_grad_(True)
    model.head.requires_grad_(True)
    control = deepcopy(model.head)
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                              lr=1e-5, weight_decay=1e-4)
    control_optim = torch.optim.AdamW(control.parameters(), lr=1e-5, weight_decay=1e-4)
    args.output.mkdir(parents=True, exist_ok=False)
    state = git_state()
    write_json(args.output / 'git.json', state)
    (args.output / 'environment.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    recipe = dict(seed=args.seed, epochs=1, lr=1e-5, weight_decay=1e-4, batch_size=32,
                  batchnorm='fixed running statistics', parent_sha256=PARENT_HASH, device='cpu')
    write_json(args.output / 'config.json', recipe)
    for batch, (images, targets, batch_ids) in enumerate(train_loader, 1):
        for logits, optimizer in [(model(images), optim),
                                  (control(features[[index[i] for i in batch_ids]]), control_optim)]:
            loss = torch.nn.functional.cross_entropy(logits, targets)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if batch % 32 == 0:
            print(f'Batch {batch}/{len(train_loader)}', flush=True)

    ref = pd.read_csv(PARENT / 'val_predictions.csv')
    predictions = {}
    summary = {}
    for arm in ('layer4', 'head_only'):
        directory = args.output / arm
        directory.mkdir()
        if arm == 'head_only':
            model.load_state_dict(parent['state_dict'])
            model.head.load_state_dict(control.state_dict())
        current = model.state_dict()
        changed = [key for key in current if not torch.equal(current[key], parent['state_dict'][key])]
        allowed = {name for name, _ in model.named_parameters() if name.startswith('head.')
                   or (arm == 'layer4' and name.startswith('encoder.layer4.'))}
        if not changed or not set(changed) <= allowed or (arm == 'layer4' and not any(
                k.startswith('encoder.layer4.') for k in changed)):
            raise RuntimeError(f'Unexpected changed tensors in {arm}')
        config = deepcopy(parent['config'])
        config['model'].update(freeze_encoder=arm == 'head_only', trainable_arm=arm)
        config['training'] = dict(recipe, optimizer='AdamW', loss='cross_entropy')
        ckpt = dict(parent, state_dict=current, config=config, best_epoch=1,
                    provenance=state, parent_sha256=PARENT_HASH)
        path = directory / 'best.pt'
        torch.save(ckpt, path)
        loaded, _, _ = load_checkpoint(path, 'cpu')
        assert all(torch.equal(value, loaded.state_dict()[key]) for key, value in current.items())
        keys, targets, probs = predict_probabilities(loaded, val_loader, 'cpu')
        metrics = save_validation(directory, keys, targets, probs, classes)
        predictions[arm] = pd.read_csv(directory / 'val_predictions.csv')
        summary[arm] = dict(**metrics, checkpoint_sha256=sha256(path), changed_tensors=len(changed),
                            versus_parent=paired_comparison(ref, predictions[arm]))
    summary['layer4_versus_head_only'] = paired_comparison(predictions['head_only'], predictions['layer4'])
    summary['elapsed_seconds'] = time.perf_counter() - start
    write_json(args.output / 'summary.json', summary)
    print(summary, flush=True)


if __name__ == '__main__':
    main()
