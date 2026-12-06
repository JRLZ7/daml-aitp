from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.ensemble import average_predictions
from src.finetune import cached_logits, configure_final_stage, frozen_prefix
from src.timm_models import state_digest


class EnsembleTests(unittest.TestCase):
    def test_aligns_ids_and_class_columns_before_averaging(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / 'a.csv', Path(directory) / 'b.csv'
            pd.DataFrame({'id': ['01', '02'], 'true_label': ['x', 'y'],
                          'p_x': [.8, .6], 'p_y': [.2, .4]}).to_csv(a, index=False)
            pd.DataFrame({'id': ['02', '01'], 'true_label': ['y', 'x'],
                          'p_y': [.9, .4], 'p_x': [.1, .6]}).to_csv(b, index=False)
            validation = pd.DataFrame({'id': ['01', '02'], 'label': ['x', 'y']})
            ids, targets, probabilities, metrics = average_predictions([a, b], validation, ['x', 'y'])
            self.assertEqual(ids, ['01', '02'])
            np.testing.assert_allclose(probabilities, [[.7, .3], [.35, .65]])
            self.assertEqual(metrics['corrected'], 1)
            self.assertEqual(metrics['regressed'], 0)

    def test_rejects_invalid_or_incomplete_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'p.csv'
            validation = pd.DataFrame({'id': ['a', 'b'], 'label': ['x', 'y']})
            valid = pd.DataFrame({'id': ['a', 'b'], 'true_label': ['x', 'y'],
                                  'p_x': [.8, .2], 'p_y': [.2, .8]})
            for kind in ['compact', 'duplicate', 'label', 'nan', 'sum', 'negative', 'extra_class']:
                frame = valid.copy()
                if kind == 'compact':
                    frame = frame[['id', 'true_label']]
                elif kind == 'duplicate':
                    frame['id'] = ['a', 'a']
                elif kind == 'label':
                    frame['true_label'] = ['y', 'y']
                elif kind == 'nan':
                    frame.loc[0, 'p_x'] = np.nan
                elif kind == 'sum':
                    frame.loc[0, 'p_x'] = .3
                elif kind == 'negative':
                    frame.loc[0, ['p_x', 'p_y']] = [-.2, 1.2]
                else:
                    frame['p_z'] = 0
                frame.to_csv(path, index=False)
                with self.subTest(kind=kind), self.assertRaises(ValueError):
                    average_predictions([path, path], validation, ['x', 'y'])


class CachedFinetuneTests(unittest.TestCase):
    def test_independent_training_exports_reloadable_control_and_tuned_model(self):
        from PIL import Image
        from timm.models.convnext import ConvNeXt
        from src.common import load_config, sha256, write_json
        from src.finetune import run
        from src.models import load_checkpoint
        from src.verify_finetune import verify_checkpoints
        from src.timm_models import input_policy, SOURCES

        class SmallSceneClassifier(nn.Module):
            def __init__(self, identifier, model_config, num_classes):
                super().__init__()
                self.encoder = ConvNeXt(num_classes=0, depths=(1, 1, 1, 1), dims=(4, 8, 16, 32))
                self.encoder.pretrained_cfg = dict(input_size=(3, 64, 64), crop_pct=1.,
                                                   interpolation='bicubic',
                                                   mean=(.485, .456, .406), std=(.229, .224, .225))
                self.head = nn.Linear(32, num_classes)

            def pretrained_backbone(self):
                return self.encoder

            def forward(self, images):
                return self.head(self.encoder(images))

        def prepare(identifier, num_classes):
            model = SmallSceneClassifier(identifier, {}, num_classes)
            transform, policy = input_policy(model)
            source = dict(identifier=identifier, revision=SOURCES[identifier], sha256='test-only',
                          model_config={'architecture': 'convnext_base'}, preprocessing=policy)
            return model, transform, policy, source

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'images').mkdir()
            (root / 'experiments/notes').mkdir(parents=True)
            (root / 'experiments/results.csv').write_text(
                'run_id,date,owner,decision_id,hypothesis,reference_run,status,code_commit,'
                'dirty_worktree,config_path,split_metadata_path,seed,architecture,pretrained_source,'
                'val_accuracy,val_examples,train_minutes,artifacts_path,notes_path\n')
            run_id = 'miniature'
            (root / f'experiments/notes/{run_id}-control.md').write_text('test-only pre-run note')
            records = pd.DataFrame({'id': [str(i) for i in range(6)],
                                    'file_path': [f'{i}.png' for i in range(6)],
                                    'label': ['x', 'y'] * 3})
            for i in range(6):
                Image.new('RGB', (70, 64), ('red' if i % 2 else 'blue')).save(root / f'images/{i}.png')
            records.to_csv(root / 'train.csv', index=False)
            pd.DataFrame({'label': ['x', 'y']}).to_csv(root / 'classes.csv', index=False)
            records.iloc[:4][['id']].to_csv(root / 'train_ids.csv', index=False)
            records.iloc[4:][['id']].to_csv(root / 'val_ids.csv', index=False)
            write_json(root / 'metadata.json', {
                'manifest_sha256': {name: sha256(root / f'{name}.csv') for name in ['train', 'classes']},
                'split_sha256': {name: sha256(root / name) for name in ['train_ids.csv', 'val_ids.csv']},
                'train_rows': 4, 'validation_rows': 2})
            config = load_config(Path(__file__).resolve().parents[1] / 'configs/convnext_finetune.yaml')
            config['data'].update(directory=str(root), split_directory=str(root), batch_size=2)
            config['training'].update(device='cpu', cpu_threads=2, warmup_epochs=2, epochs=1)
            output = root / 'outputs' / run_id
            output.mkdir(parents=True)
            provenance = {'commit': 'test-only', 'dirty': False}
            with patch('src.finetune.ROOT', root), patch('src.train.ROOT', root), \
                    patch('src.finetune.prepare_model', side_effect=prepare), \
                    patch('src.timm_models.TimmSceneClassifier', SmallSceneClassifier):
                metrics = run(config, output, provenance, 'unit-test', run_id)
                for name in [run_id, run_id + '-control']:
                    model, transform, checkpoint = load_checkpoint(root / 'outputs' / name / 'best.pt', 'cpu')
                    self.assertEqual(checkpoint['classes'], ['x', 'y'])
                    self.assertEqual(model(transform(Image.new('RGB', (70, 64))).unsqueeze(0)).shape, (1, 2))
            self.assertTrue(metrics['full_image_reload_labels_match'])
            self.assertTrue(metrics['frozen_prefix_unchanged'])
            self.assertEqual(metrics['val_examples'], 2)
            control_path = root / 'outputs' / (run_id + '-control') / 'best.pt'
            verification = verify_checkpoints(control_path, output / 'best.pt',
                                               output / 'validation_pooled.pt',
                                               control_path.parent / 'val_predictions.csv')
            self.assertTrue(verification['all_frozen_tensors_unchanged'])
            invalid = torch.load(output / 'best.pt', weights_only=True)
            invalid['state_dict']['encoder.stem.0.weight'][0, 0, 0, 0] += 1.
            torch.save(invalid, output / 'invalid.pt')
            with self.assertRaisesRegex(ValueError, 'frozen tensor'):
                verify_checkpoints(control_path, output / 'invalid.pt',
                                   output / 'validation_pooled.pt',
                                   control_path.parent / 'val_predictions.csv')
            self.assertEqual(pd.read_csv(root / 'experiments/results.csv')['run_id'].tolist(),
                             [run_id + '-control'])

    def test_real_convnext_decomposition_gradients_and_frozen_state(self):
        # Small dimensions exercise the actual timm implementation, without downloads.
        from timm.models.convnext import ConvNeXt
        torch.set_num_threads(2)
        torch.manual_seed(42)
        model = nn.Module()
        model.encoder = ConvNeXt(in_chans=3, num_classes=0, depths=(1, 1, 1, 1),
                                 dims=(4, 8, 16, 32))
        model.head = nn.Linear(32, 2)
        trainable = configure_final_stage(model)
        self.assertTrue(all(name.startswith(('encoder.stages.3.', 'head.')) for name in trainable))
        prefix = frozen_prefix(model.encoder)
        before = state_digest(prefix)
        norm_before = state_digest(model.encoder.head)
        stage_before = state_digest(model.encoder.stages[-1])
        images = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            cached = prefix(images)
        direct = model.head(model.encoder(images))
        indirect = cached_logits(model, cached)
        torch.testing.assert_close(direct, indirect)
        # Gradients through the cached route must equal those through full images.
        loss = nn.CrossEntropyLoss()
        targets = torch.tensor([0, 1])
        loss(direct, targets).backward()
        gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.requires_grad}
        model.zero_grad(set_to_none=True)
        loss(cached_logits(model, cached), targets).backward()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                torch.testing.assert_close(parameter.grad, gradients[name])
            else:
                self.assertIsNone(parameter.grad)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        optimizer.step()
        self.assertEqual(state_digest(prefix), before)
        self.assertEqual(state_digest(model.encoder.head), norm_before)
        self.assertNotEqual(state_digest(model.encoder.stages[-1]), stage_before)


if __name__ == '__main__':
    unittest.main()
