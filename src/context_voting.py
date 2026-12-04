"""Fixed three-crop context inference for the completed E037 ensemble (D-E038)."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import torch

from .category_voting import weighted_probabilities
from .common import load_config, repo_path, sha256, write_json
from .dataset import load_training_records
from .ensemble import load_prediction_arrays
from .evaluate import save_validation
from .finetune import reserve_run, result_row, snapshot_sources
from .regularization import paired_comparison
from .probability_calibration import calibrated_views
from .train import append_result
from .voting import infer_members


VIEWS = ['center', 'low', 'high']


def combine_views(views, weights):
    if len(views) == 0 or any(np.asarray(view).shape != np.asarray(views[0]).shape for view in views):
        raise ValueError('Context view shapes differ')
    weighted = [weighted_probabilities(view, weights) for view in views]
    return {'equal': np.mean([np.mean(view, axis=0) for view in views], axis=0),
            'weighted': np.mean(weighted, axis=0)}


def identical_square_views(member):
    """Only published crop_pct=1 square inputs make all three square-image views identical."""
    path = repo_path(member['checkpoint'])
    if sha256(path) != member['checkpoint_sha256']:
        raise ValueError('Context member checkpoint changed')
    if member['backend'] == 'sklearn':
        stored = joblib.load(path)
        checkpoints = stored.get('encoder_checkpoints') or [stored['encoder_checkpoint']]
    else:
        checkpoints = [torch.load(path, map_location='cpu', weights_only=True, mmap=True)]
    for checkpoint in checkpoints:
        policy = checkpoint.get('preprocessing', {})
        data = policy.get('data_config', {})
        size = data.get('input_size', [])
        if (policy.get('policy') != 'timm_published_eval' or data.get('crop_pct') != 1. or
                data.get('crop_mode', 'center') != 'center' or len(size) != 3 or size[1] != size[2]):
            return False
    return True


def verified_center(config, records, classes, metadata):
    base_path, proof_path, values_path = [repo_path(config[key]) for key in
                                         ['base_manifest', 'center_verification', 'center_probabilities']]
    base, proof = json.loads(base_path.read_text()), json.loads(proof_path.read_text())
    weights_path = base_path.parent/'weights.json'
    if (not proof['all_member_labels_match'] or not proof['both_ensemble_labels_match'] or
            proof['manifest_sha256'] != sha256(base_path) or
            proof['weights_sha256'] != sha256(weights_path) or
            base['weights_sha256'] != sha256(weights_path) or
            proof['member_probabilities_sha256'] != sha256(values_path)):
        raise ValueError('Center inference proof or source hashes differ')
    if base['classes'] != classes or base['split_metadata'] != metadata:
        raise ValueError('Context base classes/split differ')
    with np.load(values_path, allow_pickle=False) as stored:
        if (stored['ids'].tolist() != records.id.tolist() or stored['classes'].tolist() != classes or
                stored['checkpoint_sha256'].tolist() != [member['checkpoint_sha256'] for member in base['members']]):
            raise ValueError('Center member outputs have different IDs/classes/checkpoints')
        center = stored['probabilities'].copy()
    weights = np.asarray(base['weights'])
    np.testing.assert_array_equal(weights, np.asarray(json.loads(weights_path.read_text())['weights']))
    controls = combine_views([center], weights)
    for mode, values in controls.items():
        _, _, reference = load_prediction_arrays([proof_path.parent/mode/'val_predictions.csv'], records, classes)
        np.testing.assert_allclose(values, reference[0], rtol=0, atol=1e-5)
        if not np.array_equal(values.argmax(1), reference[0].argmax(1)):
            raise ValueError('Center ensemble reconstruction labels differ')
    return base, center, weights, {str(path): sha256(path) for path in [base_path, proof_path, values_path, weights_path]}


def evaluate(config, output, provenance):
    torch.set_num_threads(config['cpu_threads'])
    write_json(output/'config.json', config)
    _, records, classes, metadata = load_training_records(repo_path(config['data_directory']), repo_path(config['split_directory']))
    base, center, weights, inputs = verified_center(config, records, classes, metadata)
    inputs.update({str(repo_path(member['checkpoint'])): member['checkpoint_sha256'] for member in base['members']})
    write_json(output/'environment.json', {'python': sys.version, 'device': 'cpu', 'cpu_threads': torch.get_num_threads(),
               'packages': {name: version(name) for name in ['torch', 'torchvision', 'timm', 'numpy', 'pandas', 'scikit-learn']}})
    (output/'environment.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    audit_path = repo_path(config['fitting_context_audit'])
    inputs[str(audit_path)] = sha256(audit_path)
    write_json(output/'input_sha256.json', inputs)
    manifest = {'format_version': 1, 'architecture': 'category_context_ensemble', 'classes': classes,
                'split_metadata': metadata, 'base_manifest': config['base_manifest'],
                'base_manifest_sha256': sha256(repo_path(config['base_manifest'])), 'views': VIEWS,
                'rule': 'Mean of separately normalized per-view category ensembles; equal view weights',
                'config': config, 'provenance': provenance}
    write_json(output/'manifest.json', manifest)
    views, view_hashes, reuse_report = [center], {'center': sha256(repo_path(config['center_probabilities']))}, []
    image_root = repo_path(config['data_directory'])/'images'
    square = []
    for relative in records.file_path:
        with Image.open(image_root/relative) as image:
            square.append(image.width == image.height)
    square = np.asarray(square, dtype=bool)
    reusable = [identical_square_views(member) for member in base['members']]
    for view in VIEWS[1:]:
        started = time.perf_counter()
        recovery = config.get('completed_view_recovery')
        if recovery and view in recovery['view_sha256']:
            source = repo_path(recovery['directory'])
            source_config = json.loads((source/'config.json').read_text())
            if source_config != {key: value for key, value in config.items() if key != 'completed_view_recovery'}:
                raise ValueError('Recovered context configuration differs')
            progress_path = source/'progress.json'
            if sha256(progress_path) != recovery['progress_sha256']:
                raise ValueError('Recovered context progress changed')
            progress = json.loads(progress_path.read_text())
            original_inputs = json.loads((source/'input_sha256.json').read_text())
            if original_inputs != inputs or any(sha256(Path(path)) != digest for path, digest in original_inputs.items()):
                raise ValueError('Recovered context inputs differ')
            path = source/f'{view}_member_probabilities.npz'
            digest = recovery['view_sha256'][view]
            if view not in progress['completed_views'] or progress['view_outputs_sha256'][view] != digest or sha256(path) != digest:
                raise ValueError('Recovered context view changed or incomplete')
            with np.load(path, allow_pickle=False) as stored:
                if (stored['ids'].tolist() != records.id.tolist() or stored['classes'].tolist() != classes or
                        stored['checkpoint_sha256'].tolist() != [member['checkpoint_sha256'] for member in base['members']]):
                    raise ValueError('Recovered context rows/classes/checkpoints differ')
                arrays = stored['probabilities'].copy()
            weighted_probabilities(arrays, weights)
            import shutil
            shutil.copy2(path, output/path.name)
            views.append(arrays)
            view_hashes[view] = digest
            reuse_report.extend(item for item in json.loads((source/'identical_view_reuse.json').read_text()) if item['view'] == view)
            inputs[str(path)] = digest
            inputs[str(progress_path)] = recovery['progress_sha256']
            write_json(output/'recovered_views.json', recovery)
            print({'recovered_verified_view': view}, flush=True)
            continue
        print(f'Computing full-image context view {view}', flush=True)
        arrays = []
        for index, member in enumerate(base['members']):
            needed = np.flatnonzero(~square if reusable[index] else np.ones(len(records), dtype=bool))
            values = center[index].copy()
            if len(needed):
                single = {**base, 'members': [member]}
                values[needed] = infer_members(single, records.iloc[needed], image_root,
                                               config['batch_size'], crop_view=view)[0]
            arrays.append(values)
            reuse_report.append({'view': view, 'member': member['name'], 'computed_images': len(needed),
                                 'identical_square_images_reused': len(records)-len(needed)})
        # Validate every member distribution before preserving this view.
        weighted_probabilities(arrays, weights)
        path = output/f'{view}_member_probabilities.npz'
        np.savez_compressed(path, probabilities=np.asarray(arrays), ids=np.asarray(records.id.tolist(), dtype=str), classes=np.asarray(classes),
                            checkpoint_sha256=np.asarray([member['checkpoint_sha256'] for member in base['members']]))
        view_hashes[view] = sha256(path)
        views.append(np.asarray(arrays))
        write_json(output/'identical_view_reuse.json', reuse_report)
        write_json(output/'progress.json', {'completed_views': VIEWS[:len(views)], 'view_outputs_sha256': view_hashes})
        print({'completed_view': view, 'minutes': (time.perf_counter()-started)/60}, flush=True)
    if any(sha256(Path(path)) != expected for path, expected in inputs.items()):
        raise ValueError('Context inference source input changed during execution')
    targets = np.asarray([classes.index(label) for label in records.label])
    controls, results = combine_views([center], weights), {}
    for mode, values in combine_views(views, weights).items():
        folder = output/mode
        folder.mkdir()
        metrics = save_validation(folder, records.id.tolist(), targets, values, classes)
        reference_path = repo_path(config['center_verification']).parent/mode/'val_predictions.csv'
        reference = pd.read_csv(reference_path, dtype={'id': str})
        actual = pd.read_csv(folder/'val_predictions.csv', dtype={'id': str})
        metrics.update(center_control_correct=int((controls[mode].argmax(1) == targets).sum()),
                       paired_vs_center=paired_comparison(reference, actual))
        write_json(folder/'metrics.json', metrics)
        results[mode] = metrics
    verification = {'all_views_from_verified_or_reloaded_images': True, 'view_outputs_sha256': view_hashes,
                    'manifest_sha256': sha256(output/'manifest.json'), 'source_input_sha256': inputs,
                    'member_checkpoint_sha256': [member['checkpoint_sha256'] for member in base['members']],
                    'identical_view_reuse_sha256': sha256(output/'identical_view_reuse.json'),
                    'scope': 'Verified center plus actual low/high images; exact crop_pct1 square views reuse identical center outputs; no fitting'}
    write_json(output/'verification.json', verification)
    target = int(np.ceil(.92*len(records)))
    summary = {'variants': results, 'target_correct': target,
               'any_variant_reaches_target': any(item['correct'] >= target for item in results.values()), **verification}
    write_json(output/'metrics.json', summary)
    return summary


def predict(args):
    manifest = json.loads(args.manifest.read_text())
    calibrated = manifest['architecture'] == 'category_calibrated_ensemble'
    if (manifest['architecture'] not in ('category_context_ensemble', 'category_calibrated_ensemble') or
            manifest['views'] not in ([VIEWS, ['center']] if calibrated else [VIEWS])):
        raise ValueError('Unsupported context ensemble policy')
    if calibrated and args.mode != 'weighted':
        raise ValueError('Calibrated manifests specify their fitted weighted policy')
    base_path = repo_path(manifest['base_manifest'])
    if sha256(base_path) != manifest['base_manifest_sha256']:
        raise ValueError('Context base manifest changed')
    base = json.loads(base_path.read_text())
    if base['classes'] != manifest['classes'] or base['split_metadata'] != manifest['split_metadata']:
        raise ValueError('Context base metadata differs')
    data_dir = args.data_dir or repo_path(manifest['config']['data_directory'])
    classes = pd.read_csv(data_dir/'classes.csv')['label'].tolist()
    if classes != manifest['classes'] or args.output.exists():
        raise ValueError('Context prediction classes or output differ')
    records = pd.read_csv(data_dir/'test.csv', dtype=str)[['id', 'file_path']]
    sample = pd.read_csv(data_dir/'sample_submission.csv', dtype=str)
    if (list(sample.columns) != ['id', 'label'] or not records.id.is_unique or not sample.id.is_unique or
            set(records.id) != set(sample.id)):
        raise ValueError('Invalid test/sample IDs')
    torch.set_num_threads(args.cpu_threads)
    arrays = [infer_members(base, records, data_dir/'images', args.batch_size,
                            crop_view=None if view == 'center' else view) for view in manifest['views']]
    values = (calibrated_views(arrays, manifest['temperatures'], np.asarray(manifest['calibrated_weights'])) if calibrated else
              combine_views(arrays, np.asarray(base['weights']))[args.mode])
    labels = pd.Series([classes[index] for index in values.argmax(1)], index=records.id)
    result = pd.DataFrame({'id': sample.id, 'label': sample.id.map(labels)})
    if result.isna().any().any():
        raise ValueError('Incomplete context predictions')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f'Saved {len(result)} predictions to {args.output}; nothing uploaded.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    evaluating = commands.add_parser('evaluate')
    evaluating.add_argument('--config', type=Path, required=True)
    evaluating.add_argument('--run-id', required=True)
    evaluating.add_argument('--owner', required=True)
    predicting = commands.add_parser('predict')
    predicting.add_argument('--manifest', type=Path, required=True)
    predicting.add_argument('--data-dir', type=Path)
    predicting.add_argument('--mode', choices=['equal', 'weighted'], default='weighted')
    predicting.add_argument('--batch-size', type=int, default=4)
    predicting.add_argument('--cpu-threads', type=int, default=2)
    predicting.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'predict':
        if min(args.batch_size, args.cpu_threads) < 1:
            parser.error('Batch size and CPU threads must be positive')
        predict(args)
        return
    config = load_config(args.config)
    if min(config['batch_size'], config['cpu_threads']) < 1:
        parser.error('Batch size and CPU threads must be positive')
    output, provenance = reserve_run(args.run_id)
    snapshot_sources(output)
    started, rows = time.perf_counter(), []
    try:
        summary = evaluate(config, output, provenance)
        for mode, metrics in summary['variants'].items():
            row = result_row(args.run_id+'-'+mode, args.owner, provenance, 'category_three_crop_'+mode,
                             config['base_manifest'], 'D-E038')
            row.update(status='completed', val_accuracy=metrics['val_accuracy'], val_examples=metrics['val_examples'],
                       hypothesis='Additional room context improves the completed four-model ensemble',
                       reference_run='E037-four-model-category-v1-'+mode,
                       notes_path=f'experiments/notes/{args.run_id}.md',
                       config_path=f'outputs/{args.run_id}/config.json', artifacts_path=f'outputs/{args.run_id}/{mode}')
            rows.append(row)
        print(summary, flush=True)
    except Exception:
        (output/'failure.txt').write_text(traceback.format_exc())
        rows = [result_row(args.run_id, args.owner, provenance, 'category_three_crop', config['base_manifest'], 'D-E038')]
        raise
    finally:
        for row in rows:
            row['train_minutes'] = (time.perf_counter()-started)/60
            append_result(row)


if __name__ == '__main__':
    main()
