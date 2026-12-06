"""Compare native global features with global and region features from one pass."""

import argparse
from importlib.metadata import version
import json
import time
import traceback

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .category_voting import checked_manifest
from .classifier_screen import probabilities
from .common import load_config, repo_path, sha256, write_json
from .dataset import SceneDataset, load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .final_refit import check_hashes, fit_svm
from .finetune import reserve_run, result_row, snapshot_sources
from .fusion import align_batch, load_component, normalized_features
from .models import load_checkpoint
from .regularization import paired_comparison
from .train import append_result, extract_features


RUN_ID = 'E058-large-spatial-pooling-v1'


class RegionalEncoder(torch.nn.Module):
    def __init__(self, encoder, grid):
        super().__init__()
        self.encoder = encoder
        self.grid = grid

    def forward(self, images):
        maps = self.encoder.forward_features(images)
        global_features = self.encoder.forward_head(maps, pre_logits=True)
        regions = F.adaptive_avg_pool2d(maps, self.grid).flatten(2).transpose(1, 2)
        rows, places, channels = regions.shape
        local = self.encoder.forward_head(regions.reshape(rows*places, channels, 1, 1), pre_logits=True)
        return torch.cat([global_features, local.reshape(rows, -1)], dim=1)


def read(path):
    return json.loads(path.read_text())


def capture(module, transform, records, classes, root, batch_size, name):
    loader = DataLoader(SceneDataset(records, root, classes, transform), batch_size=batch_size, num_workers=0)
    return extract_features(module, loader, torch.device('cpu'), name)


def run(output, settings):
    config = load_config(repo_path(settings['source_config']))
    data, split = (repo_path(config['data'][key]) for key in ['directory', 'split_directory'])
    fit, val, classes, metadata = load_training_records(data, split)
    svm = repo_path('outputs/E052-convnextv2-large-svm-v1')
    control = repo_path('outputs/E053-large-six-member-equal-v1')
    baseline_report = read(control/'metrics.json')
    hashes = read(control/'input_sha256.json')
    check_hashes(hashes)
    sp = load_config(repo_path('configs/e047_final_refit.yaml'))
    manifest_path = repo_path(sp['source_manifest'])
    manifest = checked_manifest(manifest_path)
    if manifest['classes'] != classes or manifest['split_metadata'] != metadata:
        raise ValueError('E047 split or class order differs')
    path = repo_path(config['component']['checkpoint'])
    cp, expected, component_hashes = load_component(config['component'], fit, val, classes, metadata)
    if any(hashes.get(p) != h for p, h in component_hashes.items()):
        raise ValueError('E051 component hash differs')
    del cp
    model, transform, checkpoint = load_checkpoint(path, torch.device('cpu'))
    if checkpoint['architecture'] != 'convnextv2_large':
        raise ValueError('Expected the pinned ConvNeXt V2 Large')
    width = model.head.in_features
    device_model = RegionalEncoder(model.encoder, settings['grid']).eval()
    blocks, differences = [], []
    for name, records, prior in zip(['train', 'validation'], [fit, val], expected):
        batch = capture(device_model, transform, records, classes, data/'images', settings['batch_size'], name)
        values = align_batch(batch, records, classes)
        regions = values.split(width, dim=1)
        if len(regions) != settings['grid']**2+1:
            raise ValueError('Region feature count differs')
        np.testing.assert_allclose(regions[0].numpy(), prior.numpy(), rtol=1e-5, atol=1e-4)
        differences.append(float((regions[0]-prior).abs().max()))
        torch.save({'batch': batch, 'classes': classes, 'split_metadata': metadata,
                    'encoder_checkpoint_sha256': hashes[str(path)], 'grid': settings['grid']}, output/(name+'_features.pt'))
        blocks.append(normalized_features(list(regions)))
    del device_model, model, checkpoint
    bundle = joblib.load(svm/'best_bundle.joblib')
    spatial_bundle = {**bundle, 'feature_dimensions': blocks[0].shape[1],
                      'spatial_grid': settings['grid'], 'region_width': width}
    oof_paths = [manifest_path.parent/f"{member['name']}_fitting_oof_predictions.csv" for member in manifest['members']]
    ids, targets, arrays = load_prediction_arrays(oof_paths, fit, classes)
    old_votes = np.sum(arrays, axis=0)
    coverage = np.zeros(len(targets), dtype=int)
    fold_results = []
    fold_path = manifest_path.parent/'fitting_oof_folds.json'
    folds = read(fold_path)
    if folds != read(svm/'fitting_cv_folds.json'):
        raise ValueError('E052 fitting partitions differ')
    for fold in folds:
        training, heldout = set(fold['fitting_ids']), set(fold['heldout_ids'])
        if training & heldout or training | heldout != set(ids):
            raise ValueError('Invalid fitting partition')
        a, b = [np.isin(ids, list(part)) for part in [training, heldout]]
        row = {'fold': fold['fold'], 'examples': int(b.sum())}
        for kind, template, values in [('global', bundle, expected[0]), ('spatial', spatial_bundle, blocks[0])]:
            fitted, _ = fit_svm(template, values[a], targets[a], classes, metadata, config['seed'])
            pred = probabilities(fitted, normalized_features([values[b]]).double().numpy(), len(classes))
            row[kind+'_correct'] = int((pred.argmax(1) == targets[b]).sum())
            row[kind+'_vote_correct'] = int(((old_votes[b]+pred).argmax(1) == targets[b]).sum())
        coverage[b] += 1
        fold_results.append(row)
    if not (coverage == 1).all() or [r['global_vote_correct'] for r in fold_results] != [
            r['six_member_correct'] for r in baseline_report['fitting_folds']]:
        raise ValueError('Fitting control did not reproduce E053')
    classifier, warnings = fit_svm(spatial_bundle, blocks[0], targets, classes, metadata, config['seed'])
    saved = output/'spatial.joblib'
    joblib.dump({**spatial_bundle, 'classifier': classifier}, saved)
    val_x = normalized_features([blocks[1]]).double().numpy()
    spatial = probabilities(classifier, val_x, len(classes))
    np.testing.assert_array_equal(spatial, probabilities(joblib.load(saved)['classifier'], val_x, len(classes)))
    e047 = manifest_path.parent/'full-image-recheck'
    member_file = e047/'member_probabilities.npz'
    hashes[str(member_file)] = read(e047/'verification.json')['member_probabilities_sha256']
    check_hashes({str(member_file): hashes[str(member_file)]})
    old_csv = control/'val_predictions.csv'
    hashes[str(old_csv)] = sha256(old_csv)
    val_ids, truth, arrays = load_prediction_arrays([e047/'equal/val_predictions.csv', svm/'val_predictions.csv', old_csv], val, classes)
    mean, global_score, before = arrays
    np.testing.assert_allclose((5*mean+global_score)/6, before, rtol=0, atol=1e-12)
    fresh_global = probabilities(bundle['classifier'], normalized_features([expected[1]]).double().numpy(), len(classes))
    np.testing.assert_allclose(fresh_global, global_score, rtol=0, atol=1e-12)
    with np.load(member_file) as archive:
        if archive['ids'].tolist() != val_ids or archive['classes'].tolist() != classes:
            raise ValueError('E047 validation member IDs or classes differ')
        prior_members = archive['probabilities']
        np.testing.assert_allclose(prior_members.mean(0), mean, rtol=0, atol=1e-7)
    all_wrong = (before.argmax(1) != truth) & np.all(
        np.concatenate([prior_members, global_score[None]]).argmax(2) != truth, axis=0)
    vote = (5*mean+spatial)/6
    metrics = save_validation(output, val_ids, truth, vote, classes)
    paired = paired_comparison(pd.read_csv(old_csv, dtype={'id': str}), pd.read_csv(output/'val_predictions.csv', dtype={'id': str}))
    deltas = [r['spatial_vote_correct']-r['global_vote_correct'] for r in fold_results]
    wins = sum(delta > 0 for delta in deltas)
    result = {**metrics, 'paired_vs_e053': paired, 'fitting_folds': fold_results, 'fitting_net': sum(deltas),
              'fitting_wins': wins, 'global_member_correct': int((global_score.argmax(1) == truth).sum()),
              'spatial_member_correct': int((spatial.argmax(1) == truth).sum()),
              'all_prior_members_wrong': int(all_wrong.sum()),
              'spatial_member_right_on_shared_errors': int((all_wrong & (spatial.argmax(1) == truth)).sum()),
              'spatial_vote_right_on_prior_shared_errors': int((all_wrong & (vote.argmax(1) == truth)).sum()),
              'global_feature_max_differences': differences, 'checkpoint_sha256': sha256(saved), 'warnings': warnings,
              'gate_met': wins >= settings['minimum_fitting_fold_wins'] and sum(deltas) > 0 and
              metrics['correct'] >= settings['minimum_validation_correct']}
    check_hashes(hashes)
    write_json(output/'input_sha256.json', hashes)
    write_json(output/'metrics.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default=RUN_ID)
    args = parser.parse_args()
    settings = load_config(repo_path('configs/large_spatial_pooling.yaml'))
    output, provenance = reserve_run(args.run_id)
    row = result_row(args.run_id, 'Codex', provenance, 'spatial_pooled_large_svm', 'E051', 'D-E058')
    row.update(hypothesis='Four region features preserve indoor layout', reference_run='E053-large-six-member-equal-v1')
    started = time.perf_counter()
    done = {'status': 'failed'}
    try:
        torch.set_num_threads(settings['cpu_threads'])
        snapshot_sources(output)
        write_json(output/'config.json', settings)
        write_json(output/'environment.json', {name: version(name) for name in ['torch', 'timm', 'numpy', 'scikit-learn']})
        with threadpool_limits(limits=settings['cpu_threads']):
            outcome = run(output, settings)
        row.update(status='completed', val_accuracy=outcome['val_accuracy'], val_examples=outcome['val_examples'])
        done = {'status': 'completed', **outcome}
    except Exception:
        (output/'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        row['train_minutes'] = (time.perf_counter()-started)/60
        try:
            append_result(row)
        except Exception:
            done = {'status': 'failed', 'reason': 'Could not record experiment'}
            raise
        finally:
            write_json(output/'completion.json', done)
            print(json.dumps(done), flush=True)


if __name__ == '__main__':
    main()
