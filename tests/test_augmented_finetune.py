from pathlib import Path
import json
import tempfile
import copy
import shutil
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
import pandas as pd
from torchvision.transforms import ToTensor

from src.augmented_finetune import (MultiViewActivations, TrainableEMA, assert_frozen_state,
                                    mix_training_batch, validate_cache_initialization)


class AugmentedFinetuneTests(unittest.TestCase):
    def test_tiny_real_encoder_training_export_tta_and_full_image_reload(self):
        self._run_tiny_training(0.)

    def test_mixup_training_export_tta_and_full_image_reload(self):
        self._run_tiny_training(.4)

    def test_deeper_cache_creation_training_and_full_image_reload(self):
        self._run_tiny_training(.4, stage2_blocks=1)

    def test_exact_mixup_restart_matches_uninterrupted_training(self):
        self._run_tiny_training(.4, restart=True)

    def test_exact_deeper_restart_matches_uninterrupted_training(self):
        self._run_tiny_training(.4, stage2_blocks=1, restart=True)

    def _run_tiny_training(self, mixup_alpha, stage2_blocks=0, restart=False):
        from timm.models.convnext import ConvNeXt
        from src.augmented_finetune import run
        from src.common import sha256, write_json
        from src.evaluate import save_validation
        from src.finetune import frozen_prefix
        from src.timm_models import state_digest
        from src.convnext_suffix import prefix_for_suffix
        from src.deeper_cache import build_cache

        class TinyScene(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = ConvNeXt(num_classes=0, depths=(1, 1, 1, 1), dims=(4, 8, 16, 32))
                self.head = torch.nn.Linear(32, 2)

            def forward(self, images):
                return self.head(self.encoder(images))

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images_root = root / 'data/images'
            images_root.mkdir(parents=True)
            generator = np.random.default_rng(42)
            tensors = []
            for index in range(6):
                image = Image.fromarray(generator.integers(0, 255, (64, 64, 3), dtype=np.uint8))
                image.save(images_root / f'{index}.png')
                tensors.append(ToTensor()(image))
            records = pd.DataFrame({'id': [f'i{i}' for i in range(6)],
                                    'file_path': [f'{i}.png' for i in range(6)],
                                    'label': ['left', 'right'] * 3})
            fit, val = records.iloc[:4], records.iloc[4:]
            classes, metadata, source = ['left', 'right'], {'split': 'test-only'}, {'source': 'test-only'}
            policy = {'policy': 'test-only', 'data_config': {'input_size': [3, 64, 64],
                                                          'mean': [0., 0., 0.], 'std': [1., 1., 1.]}}
            initial_dir, cache_dir, output = root/'initial', root/'cache', root/'run'
            for path in [initial_dir, cache_dir, output]:
                path.mkdir()
            model = TinyScene().eval()
            checkpoint = {'architecture': 'convnext_base', 'classes': classes, 'split_metadata': metadata, 'preprocessing': policy,
                          'pretrained_source': source, 'state_dict': model.state_dict()}
            initial_path = initial_dir/'best.pt'
            torch.save(checkpoint, initial_path)
            with torch.inference_mode():
                values = prefix_for_suffix(model.encoder, stage2_blocks)(torch.stack(tensors)).numpy()
                initial_probs = model(torch.stack(tensors[4:])).softmax(1).numpy()
            save_validation(initial_dir, val.id.tolist(), np.array([0, 1]), initial_probs, classes)
            paths = []
            for name, data in [('train0', values[:4]), ('train1', values[:4]),
                               ('center', values[4:])]:
                path = cache_dir/f'{name}.npy'
                np.save(path, data)
                paths.append(path)
            with torch.inference_mode():
                flipped = prefix_for_suffix(model.encoder, stage2_blocks)(torch.stack(tensors[4:]).flip(-1)).numpy()
            np.save(cache_dir/'hflip.npy', flipped)
            paths.append(cache_dir/'hflip.npy')
            cache = {'complete': True, 'initial_checkpoint_sha256': sha256(initial_path),
                     'classes': classes, 'split_metadata': metadata, 'preprocessing': policy,
                     'pretrained_source': source,
                     'augmentation': {'views': 1, 'scale': [.7, 1.], 'ratio': [.8, 1.25],
                                      'horizontal_flip': .5, 'color_jitter': [.1, .1, .1, .03]}, 'seed': 42,
                     'frozen_prefix_sha256': state_digest(prefix_for_suffix(model.encoder, stage2_blocks)),
                     'stage2_trainable_blocks': stage2_blocks,
                     'splits': {'train': {'ids': fit.id.tolist(), 'targets': [0, 1, 0, 1]},
                                'validation': {'ids': val.id.tolist(), 'targets': [0, 1]}},
                     'train_views': [str(paths[0]), str(paths[1])],
                     'validation_views': {'center': str(paths[2]), 'hflip': str(paths[3])},
                     'file_sha256': {str(path): sha256(path) for path in paths}}
            (cache_dir/'augmentation_cache.json').write_text(json.dumps(cache))
            for path in [root/'old/weighted', root/'old/full-image-recheck/weighted',
                         root/'old/equal', root/'old/full-image-recheck/equal']:
                path.mkdir(parents=True)
                save_validation(path, val.id.tolist(), np.array([0, 1]), initial_probs, classes)
            write_json(root/'old/weights.json', {'weights': [[1., 1.]]})
            reference_manifest = {'classes': classes, 'split_metadata': metadata, 'weights': [[1., 1.]],
                'weights_sha256': sha256(root/'old/weights.json'),
                'config': {'data_directory': str(root/'data'), 'split_directory': str(root)},
                'members': [{'name': 'control', 'backend': 'neural', 'checkpoint': str(initial_path),
                             'checkpoint_sha256': sha256(initial_path)}]}
            write_json(root/'old/manifest.json', reference_manifest)
            np.savez_compressed(root/'old/full-image-recheck/member_probabilities.npz',
                probabilities=initial_probs[None], ids=np.asarray(val.id.tolist(), dtype=str),
                classes=np.asarray(classes), checkpoint_sha256=np.asarray([sha256(initial_path)]))
            write_json(root/'old/full-image-recheck/verification.json', {'both_ensemble_labels_match': True,
                'all_member_labels_match': True, 'manifest_sha256': sha256(root/'old/manifest.json'),
                'weights_sha256': sha256(root/'old/weights.json'),
                'member_probabilities_sha256': sha256(root/'old/full-image-recheck/member_probabilities.npz')})
            config = {'project': {'seed': 42}, 'data': {'directory': str(root/'data'), 'split_directory': str(root), 'batch_size': 2},
                      'model': {'pretrained_weights': 'test-only'},
                      'source': {'checkpoint': str(initial_path), 'augmentation_cache': str(cache_dir),
                                 'expected_checkpoint_sha256': sha256(initial_path)},
                      'augmentation': {'views': 1, 'scale': [.7, 1.], 'ratio': [.8, 1.25],
                                       'horizontal_flip': .5, 'color_jitter': [.1, .1, .1, .03]},
                      'experiment': {}, 'cache': {'batch_size': 2},
                      'training': {'cpu_threads': 1, 'epochs': 1, 'label_smoothing': .1, 'final_lr_factor': .1,
                                   'ema_decay': .5, 'mixup_alpha': mixup_alpha, 'encoder_learning_rate': 1e-5, 'head_learning_rate': 1e-4,
                                   'stage2_trainable_blocks': stage2_blocks, 'stage2_learning_rate': 5e-6,
                                   'weight_decay': .05, 'target_accuracy': 1., 'stop_on_target': True},
                      'inference': {'old_ensemble_predictions': str(root/'old/weighted/val_predictions.csv'), 'new_tta_weight': .5,
                                    'reference_manifest': str(root/'old/manifest.json'),
                                    'reference_manifest_sha256': sha256(root/'old/manifest.json'), 'reference_mode': 'weighted'}}
            if restart:
                config['training'].update(epochs=2, stop_on_target=False)

            def reload_model(path, device):
                saved = torch.load(path, map_location='cpu', weights_only=True)
                restored = TinyScene().eval()
                restored.load_state_dict(saved['state_dict'])
                return restored, ToTensor(), saved

            if stage2_blocks:
                with patch('src.deeper_cache.load_checkpoint', side_effect=reload_model), \
                        patch('src.deeper_cache.load_training_records', return_value=(fit, val, classes, metadata)):
                    cache_verification = build_cache(config, cache_dir)
                self.assertTrue(cache_verification['sampled_boundary_composition_matches'])
            from src.training_state import save_epoch_state

            def capture_epoch(*args, **kwargs):
                save_epoch_state(*args, **kwargs)
                if restart:
                    shutil.copy2(args[0]/'resume.pt', root/f'epoch{len(args[10])}.pt')

            with patch('src.augmented_finetune.load_checkpoint', side_effect=reload_model), \
                    patch('src.augmented_finetune.load_training_records', return_value=(fit, val, classes, metadata)), \
                    patch('src.augmented_finetune.save_epoch_state', side_effect=capture_epoch):
                metrics = run(config, output, {'commit': 'test-only', 'dirty': False})
            self.assertTrue(metrics['full_image_labels_match_all_variants'])
            self.assertEqual(set(metrics['variants']), {'center', 'tta', 'ensemble'})
            self.assertEqual(metrics['epochs_completed'], config['training']['epochs'])
            self.assertTrue((output/'best.pt').exists())
            for variant in ['center', 'tta', 'ensemble']:
                self.assertTrue((output/'full-image-recheck'/variant/'val_predictions.csv').exists())
                self.assertEqual(metrics['fresh_predictions_sha256'][variant],
                                 sha256(output/'full-image-recheck'/variant/'val_predictions.csv'))
            history = json.loads((output/'history.json').read_text())
            key = 'train_mixed_target_accuracy_online' if mixup_alpha else 'train_view_accuracy_online'
            self.assertTrue(0 <= history[0][key] <= 1)
            from src.augmented_predict import infer_variant, predict as predict_augmented
            with patch('src.augmented_predict.load_checkpoint', side_effect=reload_model), \
                    patch('src.voting.load_checkpoint', side_effect=reload_model):
                for variant in ['center', 'tta', 'ensemble']:
                    actual = infer_variant(output, val, images_root, classes, variant, 2)
                    expected_path = output/'val_predictions.csv' if variant == 'center' else output/variant/'val_predictions.csv'
                    expected_values = pd.read_csv(expected_path)[['p_'+name for name in classes]].to_numpy()
                    np.testing.assert_allclose(actual, expected_values, rtol=0, atol=1e-5)
                    np.testing.assert_array_equal(actual.argmax(1), expected_values.argmax(1))
                pd.DataFrame({'label': classes}).to_csv(root/'data/classes.csv', index=False)
                val[['id', 'file_path']].to_csv(root/'data/test.csv', index=False)
                pd.DataFrame({'id': val.id.tolist()[::-1], 'label': ['']*len(val)}).to_csv(root/'data/sample_submission.csv', index=False)
                args = SimpleNamespace(run_dir=output, data_dir=root/'data', variant='ensemble',
                                       batch_size=2, cpu_threads=1, output=root/'submission.csv')
                predict_augmented(args)
                exported = pd.read_csv(args.output)
                expected_frame = pd.read_csv(output/'ensemble/val_predictions.csv').set_index('id').loc[val.id.tolist()[::-1]]
                self.assertEqual(exported.id.tolist(), val.id.tolist()[::-1])
                self.assertEqual(exported.label.tolist(), expected_frame.pred_label.tolist())
            invalid_policy = copy.deepcopy(config)
            invalid_policy['inference']['reference_mode'] = 'equal'  # CSV path still names weighted.
            invalid_policy_output = root/'invalid_policy'
            invalid_policy_output.mkdir()
            with patch('src.augmented_finetune.load_checkpoint', side_effect=reload_model), \
                    patch('src.augmented_finetune.load_training_records', return_value=(fit, val, classes, metadata)):
                with self.assertRaisesRegex(ValueError, 'policy differs'):
                    run(invalid_policy, invalid_policy_output, {'commit': 'reject-policy-test', 'dirty': False})
            if restart:
                def assert_equal(left, right):
                    if isinstance(left, torch.Tensor):
                        self.assertTrue(torch.equal(left, right))
                    elif isinstance(left, dict):
                        self.assertEqual(left.keys(), right.keys())
                        for key in left: assert_equal(left[key], right[key])
                    elif isinstance(left, (tuple, list)):
                        self.assertEqual(len(left), len(right))
                        for a, b in zip(left, right): assert_equal(a, b)
                    else:
                        self.assertEqual(left, right)

                expected = torch.load(output/'resume.pt', weights_only=True)
                # A newer, incomplete best write must not invalidate an older epoch state.
                interrupted = root/'interrupted'
                interrupted.mkdir()
                (interrupted/'best.pt').write_bytes(b'incomplete newer checkpoint')
                for epoch in [0, 1, 2]:
                    resumed_output = root/f'resumed{epoch}'
                    resumed_output.mkdir()
                    state_path = interrupted/f'epoch{epoch}.pt'
                    shutil.copy2(root/f'epoch{epoch}.pt', state_path)
                    resumed_config = copy.deepcopy(config)
                    digest = sha256(state_path).upper() if epoch == 1 else sha256(state_path)
                    resumed_config['resume_state'] = {'path': str(state_path), 'sha256': digest}
                    with patch('src.augmented_finetune.load_checkpoint', side_effect=reload_model), \
                            patch('src.augmented_finetune.load_training_records', return_value=(fit, val, classes, metadata)):
                        resumed_metrics = run(resumed_config, resumed_output, {'commit': 'resumed-test', 'dirty': False})
                    self.assertEqual(resumed_metrics['resumed_from_epoch'], epoch)
                    self.assertEqual(resumed_metrics['variants'], metrics['variants'])
                    self.assertEqual(resumed_metrics['best_epoch'], metrics['best_epoch'])
                    actual_checkpoint = torch.load(resumed_output/'best.pt', weights_only=True)
                    original_checkpoint = torch.load(output/'best.pt', weights_only=True)
                    assert_equal(actual_checkpoint['state_dict'], original_checkpoint['state_dict'])
                    if epoch < 2:
                        actual = torch.load(resumed_output/'resume.pt', weights_only=True)
                        for key in ['raw_model', 'optimizer', 'scheduler', 'ema', 'shuffle_rng', 'mixup_rng',
                                    'torch_rng', 'python_rng', 'numpy_rng']:
                            assert_equal(actual[key], expected[key])
                invalid = copy.deepcopy(resumed_config)
                invalid['training']['head_learning_rate'] *= 2
                invalid_output = root/'invalid_recipe'
                invalid_output.mkdir()
                with patch('src.augmented_finetune.load_checkpoint', side_effect=reload_model), \
                        patch('src.augmented_finetune.load_training_records', return_value=(fit, val, classes, metadata)):
                    with self.assertRaisesRegex(ValueError, 'Restart recipe'):
                        run(invalid, invalid_output, {'commit': 'reject-test', 'dirty': False})
                from src.training_state import restore_epoch_state
                with self.assertRaisesRegex(ValueError, 'pinned hash'):
                    restore_epoch_state({'path': str(state_path), 'sha256': '0'*64}, None, None, None, None,
                                        None, None, None, None, None, None)
                corrupt = copy.deepcopy(expected)
                corrupt['selected_checkpoint_bytes'] = b'incomplete checkpoint bytes'
                corrupt_path = root/'corrupt_selected.pt'
                torch.save(corrupt, corrupt_path)
                with self.assertRaisesRegex(ValueError, 'selected checkpoint bytes differ'):
                    restore_epoch_state({'path': str(corrupt_path), 'sha256': sha256(corrupt_path)},
                        None, None, None, None, None, None, None, config,
                        expected['input_sha256'], expected['frozen_prefix_sha256'])
            recovered_output = root/'recovery'
            recovered_output.mkdir()
            recovered_config = {**config, 'selected_recovery': {'checkpoint': str(output/'best.pt'),
                'checkpoint_sha256': sha256(output/'best.pt'), 'epochs_completed': metrics['epochs_completed']}}
            with patch('src.augmented_finetune.load_checkpoint', side_effect=reload_model), \
                    patch('src.augmented_finetune.load_training_records', return_value=(fit, val, classes, metadata)):
                recovered_metrics = run(recovered_config, recovered_output, {'commit': 'recovery-test', 'dirty': False})
            self.assertTrue(recovered_metrics['verification_only_partial_run'])
            self.assertEqual(recovered_metrics['variants'], metrics['variants'])
            self.assertEqual(sha256(recovered_output/'best.pt'), sha256(output/'best.pt'))

    def test_mixup_is_reproducible_preserves_inputs_and_rng(self):
        values = torch.arange(16, dtype=torch.float32).reshape(4, 1, 2, 2)
        labels = torch.arange(4)
        original = values.clone()
        state = torch.random.get_rng_state().clone()
        mixed, paired, coefficient = mix_training_batch(values, labels, .4, np.random.default_rng(76))
        again = mix_training_batch(values, labels, .4, np.random.default_rng(76))
        self.assertTrue(0 < coefficient < 1)
        torch.testing.assert_close(mixed, coefficient*values+(1-coefficient)*values[paired])
        self.assertTrue(torch.equal(mixed, again[0]))
        self.assertTrue(torch.equal(values, original))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))
        for invalid in [0, -1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                mix_training_batch(values, labels, invalid, np.random.default_rng(1))

    def test_cache_reuse_requires_opt_in_pinned_producer_and_identical_prefix(self):
        from src.common import sha256
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)/'control.pt'
            checkpoint.write_bytes(b'independent control')
            cache = {'complete': True, 'initial_checkpoint_sha256': 'producer', 'frozen_prefix_sha256': 'same-prefix'}
            for source in [{}, {'allow_equivalent_frozen_prefix': True},
                           {'allow_equivalent_frozen_prefix': True, 'cache_producer_checkpoint_sha256': 'wrong'}]:
                with self.assertRaisesRegex(ValueError, 'does not match'):
                    validate_cache_initialization(cache, checkpoint, source, 'same-prefix')
            source = {'allow_equivalent_frozen_prefix': True, 'cache_producer_checkpoint_sha256': 'producer'}
            validate_cache_initialization(cache, checkpoint, source, 'same-prefix')
            with self.assertRaisesRegex(ValueError, 'prefix differs'):
                validate_cache_initialization(cache, checkpoint, source, 'changed-prefix')
            cache['initial_checkpoint_sha256'] = sha256(checkpoint)
            validate_cache_initialization(cache, checkpoint, {}, 'same-prefix')
            cache['complete'] = False
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                validate_cache_initialization(cache, checkpoint, {}, 'same-prefix')

    def test_ema_leaves_frozen_parameters_untouched_and_restores_raw_on_exception(self):
        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
        model[0].requires_grad_(False)
        ema = TrainableEMA(model, .5)
        self.assertEqual(set(ema.values), {'1.weight', '1.bias'})
        frozen = model[0].weight.detach().clone()
        initial = model[1].weight.detach().clone()
        with torch.no_grad():
            model[1].weight.add_(1)
        ema.update(model)
        raw = model[1].weight.detach().clone()
        with self.assertRaisesRegex(RuntimeError, 'test restore'):
            with ema.apply(model):
                torch.testing.assert_close(model[1].weight, initial+.5)
                self.assertTrue(torch.equal(model[0].weight, frozen))
                raise RuntimeError('test restore')
        self.assertTrue(torch.equal(model[1].weight, raw))
        self.assertTrue(torch.equal(model[0].weight, frozen))

    def test_each_image_cycles_all_views_without_target_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for view in range(3):
                path = Path(directory) / f'view{view}.npy'
                np.save(path, np.full((4, 2, 3, 3), view, dtype=np.float32))
                paths.append(path)
            labels, ids = torch.tensor([0, 1, 0, 1]), ['a', 'b', 'c', 'd']
            dataset = MultiViewActivations(paths, labels, ids, 42)
            try:
                observed = [set() for _ in ids]
                for epoch in range(3):
                    dataset.set_epoch(epoch)
                    for index in range(4):
                        values, target = dataset[index]
                        observed[index].add(float(values[0, 0, 0]))
                        self.assertEqual(target, labels[index])
                self.assertEqual(observed, [{0., 1., 2.}] * 4)
            finally:
                dataset.close()

    def test_raw_state_guard_rejects_accidental_prefix_or_normalization_changes(self):
        initial = {'encoder.stem.weight': torch.ones(2), 'encoder.head.norm.weight': torch.ones(2),
                   'encoder.stages.3.weight': torch.ones(2), 'head.weight': torch.ones(2)}
        selected = {name: value.clone() for name, value in initial.items()}
        selected['encoder.stages.3.weight'].add_(1)
        selected['head.weight'].add_(1)
        result = assert_frozen_state(initial, selected)
        self.assertEqual(result['changed_final_stage_tensors'], 1)
        selected['encoder.head.norm.weight'].add_(1)
        with self.assertRaisesRegex(ValueError, 'Frozen state changed'):
            assert_frozen_state(initial, selected)


if __name__ == '__main__':
    unittest.main()
