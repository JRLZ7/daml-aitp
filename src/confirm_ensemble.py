"""Refit the locked E001/E004 heads and verify the ensemble on a second split."""
import argparse
from pathlib import Path
import sys
import subprocess

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, TensorDataset

from .common import ROOT, git_state, seed_everything, sha256, write_json
from .dataset import SceneDataset, load_training_records
from .evaluate import predict_probabilities, save_validation
from .models import load_checkpoint
from .regularization import paired_comparison

SOURCE_HASH = '11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca'
DATA = ROOT / 'data/raw'
ARMS = [
    ('center', 'E001-windows-20261121-152744', 30, 'pretrained_weights_transforms'),
    ('whole', 'E004-windows-whole-image', 16, 'whole_image_pad'),
]


def draw_split(directory):
    original_fit, original_val, classes, old = load_training_records(DATA, ROOT / 'splits')
    old_fit = original_fit.sort_values('id')
    _, val = train_test_split(old_fit, test_size=1066, random_state=2027, stratify=old_fit.label)
    all_rows = pd.concat([old_fit, original_val]).sort_values('id')
    fit = all_rows[~all_rows.id.isin(val.id)]
    assert set(val.id).isdisjoint(original_val.id)
    directory.mkdir()
    hashes = {}
    for name, frame in [('train_ids.csv', fit), ('val_ids.csv', val.sort_values('id'))]:
        path = directory / name
        path.write_bytes(frame[['id']].to_csv(index=False, lineterminator='\n').encode())
        hashes[name] = sha256(path)
    write_json(directory / 'metadata.json', dict(old, seed=2027, split_sha256=hashes,
               split_method='Stratified 1066 from sorted original fitting IDs; fit on complement',
               config_sha256=sha256(Path(__file__))))
    return load_training_records(DATA, directory), all_rows, old


def refit(arm, output, records, all_rows, old_metadata, provenance):
    name, source_run, epochs, policy = arm
    fit, val, classes, metadata = records
    source = ROOT / 'outputs' / source_run
    model, _, checkpoint = load_checkpoint(source / 'best.pt', 'cpu')
    cache = torch.load(source / 'features.pt', weights_only=True, map_location='cpu')
    assert checkpoint['config']['model']['preprocessing'] == policy
    assert checkpoint['pretrained_source']['sha256'] == cache['source']['sha256'] == SOURCE_HASH
    assert cache['split_metadata'] == checkpoint['split_metadata'] == old_metadata
    assert cache['classes'] == checkpoint['classes'] == classes
    x1, y1, ids1 = cache['batches']['train']
    x2, y2, ids2 = cache['batches']['validation']
    ids = pd.Index(ids1 + ids2)
    x, y = torch.cat([x1, x2]), torch.cat([y1, y2])
    assert ids.is_unique and set(ids) == set(all_rows.id)
    assert all_rows.set_index('id').loc[ids].label.tolist() == [classes[i] for i in y.tolist()]
    train_idx, val_idx = ids.get_indexer(fit.id), ids.get_indexer(val.id)
    torch.manual_seed(42)
    model.head.reset_parameters()
    loader = DataLoader(TensorDataset(x[train_idx], y[train_idx]), batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(42))
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=.001, weight_decay=.0001)
    for _ in range(epochs):
        for features, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(model.head(features), targets).backward()
            optimizer.step()
    with torch.no_grad():
        cached = model.head(x[val_idx]).softmax(1).numpy()
    directory = output / name
    directory.mkdir()
    config = checkpoint['config']
    config.pop('experiment', None)
    config['training'].update(epochs=epochs, selection_metric='fixed_final_epoch')
    config['data']['split_directory'] = str(output / 'split')
    path = directory / 'best.pt'
    torch.save(dict(checkpoint, state_dict=model.state_dict(), split_metadata=metadata,
                    best_epoch=epochs, provenance=provenance, config=config), path)
    loaded, transform, _ = load_checkpoint(path, 'cpu')
    dataset = SceneDataset(val, DATA / 'images', classes, transform)
    keys, targets, probs = predict_probabilities(loaded, DataLoader(dataset, batch_size=32), 'cpu')
    assert keys == val.id.tolist() and np.array_equal(targets, y[val_idx].numpy())
    np.testing.assert_allclose(probs, cached, atol=1e-5, rtol=1e-4)
    assert np.array_equal(probs.argmax(1), cached.argmax(1))
    result = save_validation(directory, keys, targets, probs, classes)
    result.update(epochs=epochs, checkpoint_sha256=sha256(path), source_run=source_run)
    print(name, result, flush=True)
    return probs, targets, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    seed_everything(42)
    torch.set_num_threads(4)
    provenance = git_state()
    write_json(output / 'git.json', provenance)
    (output / 'environment.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    records, all_rows, old_metadata = draw_split(output / 'split')
    _, val, classes, _ = records
    center, labels, center_result = refit(ARMS[0], output, records, all_rows, old_metadata, provenance)
    whole, labels2, whole_result = refit(ARMS[1], output, records, all_rows, old_metadata, provenance)
    assert np.array_equal(labels, labels2)
    combined = (center.astype('float64') + whole) / 2
    ensemble = output / 'ensemble'
    ensemble.mkdir()
    result = save_validation(ensemble, val.id.tolist(), labels, combined, classes)
    a = pd.read_csv(output / 'center/val_predictions.csv')
    b = pd.read_csv(ensemble / 'val_predictions.csv')
    summary = dict(center=center_result, whole=whole_result, ensemble=result,
                   versus_center=paired_comparison(a,b), development_validation_overlap=0)
    write_json(output / 'summary.json', summary)
    print(summary, flush=True)


if __name__ == '__main__':
    main()
