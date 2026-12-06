"""Cache and adapt the final large ConvNeXt block for fixed class confusions."""

import argparse
from datetime import datetime, timezone

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .common import repo_path, sha256, write_json
from .dataset import SceneDataset, load_training_records
from .member_pooling import RUN_ID as ARCHIVE_RUN, base_weights
from .models import load_checkpoint
from .seven_member_vote import read
from .uncertainty_vote import RUN_ID as CONTROL


RUN_ID = 'E096-targeted-last-block-v1'
CACHE = 'E096-last-block-cache'
MODEL = 'outputs/E051-convnextv2-large-frozen-v1/best.pt'
PAIRS = (('bookstore', 'library'), ('bakery', 'deli'), ('classroom', 'kindergarden'),
         ('deli', 'grocerystore'), ('bar', 'restaurant'), ('airport_inside', 'subway'),
         ('children_room', 'nursery'), ('bedroom', 'children_room'), ('livingroom', 'waitingroom'))
GROUPS = (('bookstore', 'library'), ('bakery', 'deli', 'grocerystore'), ('classroom', 'kindergarden'),
          ('bar', 'restaurant'), ('airport_inside', 'subway'), ('bedroom', 'children_room', 'nursery'),
          ('livingroom', 'waitingroom'))
ARCHIVE = f'outputs/{ARCHIVE_RUN}/member_fitting_probabilities.npz'
BATCH = 12
THREADS = 8


def deadline_guard(deadline):
    if datetime.now(timezone.utc) >= deadline:
        raise TimeoutError('The experiment reached its configured UTC cutoff')


def pair_routes(scores, pairs):
    leaders = np.sort(np.argsort(-scores, axis=1, kind='stable')[:, :2], axis=1)
    routed = np.full(len(scores), -1, dtype=np.int64)
    for index, pair in enumerate(pairs):
        routed[(leaders == pair).all(1)] = index
    return routed


def groups_and_pairs(classes):
    labels = sorted(classes.index(name) for group in GROUPS for name in group)
    pair_ids = [np.sort([classes.index(name) for name in pair]) for pair in PAIRS]
    group_map = {classes.index(name): index for index, group in enumerate(GROUPS) for name in group}
    return labels, pair_ids, torch.tensor([group_map[label] for label in labels], dtype=torch.long)


def split_last_block(model):
    stage = model.encoder.stages[-1]
    prefix = nn.Sequential(model.encoder.stem, *list(model.encoder.stages.children())[:-1],
                           stage.downsample, *list(stage.blocks.children())[:-1]).eval()
    return prefix, stage.blocks[-1]


def load_source(classes, metadata):
    path = repo_path(MODEL)
    digest = sha256(path)
    if digest != read(path.parent/'metrics.json')['checkpoint_sha256']:
        raise ValueError('E051 checkpoint differs from the verified frozen source')
    model, transform, checkpoint = load_checkpoint(path, 'cpu')
    if checkpoint['classes'] != classes or checkpoint['split_metadata'] != metadata:
        raise ValueError('E051 class or split provenance differs')
    return model.eval().requires_grad_(False), transform, digest


def fitting_control(fit, classes):
    root = repo_path('outputs')
    with np.load(repo_path(ARCHIVE), allow_pickle=False) as stored:
        voters, labels, folds = (stored[key] for key in ('probabilities', 'targets', 'folds'))
        if (stored['ids'].tolist() != fit.id.tolist() or stored['classes'].tolist() != classes or
                labels.tolist() != [classes.index(label) for label in fit.label]):
            raise ValueError('E062 fitting vote archive does not match the shared split')
    selection = read(root/CONTROL/'selection.json')
    control = base_weights(voters, selection['selected'])[0]
    expected = [row['seven_correct']+gain for row, gain in zip(selection['equal_fitting_folds'],
                                                              selection['selected']['fold_deltas'], strict=True)]
    if [int(((control.argmax(1) == labels) & (folds == fold)).sum()) for fold in np.unique(folds)] != expected:
        raise ValueError('Fitting baseline did not reproduce E062')
    return control, labels, folds


@torch.no_grad()
def activations_for(prefix, transform, records, data, classes, deadline):
    loader = DataLoader(SceneDataset(records, data/'images', classes, transform), batch_size=4, num_workers=0)
    captured, ids = [], []
    for images, _, batch_ids in tqdm(loader, desc='Cache penultimate block', mininterval=15):
        deadline_guard(deadline)
        captured.append(prefix(images))
        ids.extend(batch_ids)
    if ids != records.id.tolist():
        raise ValueError('Cached rows differ from the requested split records')
    return torch.cat(captured), ids


def cache(deadline):
    torch.set_num_threads(THREADS)
    directory = repo_path('outputs')/CACHE
    directory.mkdir(parents=True, exist_ok=False)
    data = repo_path('data')
    fit, _, classes, metadata = load_training_records(data, repo_path('splits'))
    labels, pairs, _ = groups_and_pairs(classes)
    control, targets, _ = fitting_control(fit, classes)
    mask = np.isin(targets, labels) | (pair_routes(control, pairs) >= 0)
    indices = np.flatnonzero(mask)
    model, transform, digest = load_source(classes, metadata)
    prefix, _ = split_last_block(model)
    cached, ids = activations_for(prefix, transform, fit.iloc[indices], data, classes, deadline)
    temporary = directory/'cache.pending.pt'
    path = directory/'fitting_activations.pt'
    torch.save({'features': cached, 'ids': ids, 'indices': indices.tolist(), 'classes': classes,
                'split_metadata': metadata, 'checkpoint_sha256': digest, 'probability_archive_sha256': sha256(repo_path(ARCHIVE))}, temporary)
    temporary.replace(path)
    proof = {'rows': len(ids), 'sha256': sha256(path), 'shape': list(cached.shape), 'checkpoint_sha256': digest}
    write_json(directory/'completion.json', proof)
    print(proof, flush=True)


def parse_deadline(raw):
    value = datetime.fromisoformat(raw.replace('Z', '+00:00'))
    if value.tzinfo is None:
        raise ValueError('Use an ISO timestamp with a UTC offset')
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deadline-utc', required=True)
    args = parser.parse_args()
    cache(parse_deadline(args.deadline_utc))
