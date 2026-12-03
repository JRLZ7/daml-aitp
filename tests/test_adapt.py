import copy
from collections import OrderedDict
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from src.adapt import AugmentedRecords, configure_scope, frozen_verification, train_epoch


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 4, 1)
        self.stages = nn.Sequential(*[nn.Conv2d(4, 4, 1) for _ in range(4)])
        self.head = nn.Sequential(OrderedDict([
            ('norm', nn.GroupNorm(1, 4)), ('pool', nn.AdaptiveAvgPool2d(1)), ('flatten', nn.Flatten())]))

    def forward(self, images):
        return self.head(self.stages(self.stem(images)))


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = TinyEncoder()
        self.head = nn.Linear(4, 2)

    def forward(self, images):
        return self.head(self.encoder(images))


class AdaptationTests(unittest.TestCase):
    def test_augmentation_is_per_id_epoch_and_preserves_external_rng(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = Image.new('RGB', (24, 16), 'red')
            image.paste('blue', (0, 0, 12, 8))
            image.save(root / 'one.jpg')
            frame = pd.DataFrame({'id': ['neutral_id'], 'file_path': ['one.jpg'], 'label': ['room']})
            transform = transforms.Compose([transforms.RandomResizedCrop(8),
                                             transforms.ColorJitter(.2, .2, .2, .02), transforms.ToTensor()])
            first = AugmentedRecords(frame, root, ['room'], transform, 42, 1)
            torch.manual_seed(11)
            state = torch.get_rng_state().clone()
            a = first[0][0]
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            torch.manual_seed(987)
            self.assertTrue(torch.equal(a, first[0][0]))
            next_epoch = AugmentedRecords(frame, root, ['room'], transform, 42, 2)
            self.assertFalse(torch.equal(a, next_epoch[0][0]))

    def test_scope_updates_only_declared_parameters(self):
        training = {'head_lr': .01, 'backbone_lr': .001, 'weight_decay': .01}
        torch.set_num_threads(2)
        for scope in ('head-control', 'last-stage', 'full'):
            torch.manual_seed(42)
            model = TinyModel()
            parent = {n: v.clone() for n, v in model.state_dict().items()}
            groups = configure_scope(model, scope, training)
            optimizer = torch.optim.AdamW(groups)
            nn.CrossEntropyLoss()(model(torch.rand(3, 3, 8, 8)), torch.tensor([0, 1, 0])).backward()
            optimizer.step()
            verification = frozen_verification(model, parent)
            changed = verification['changed_trainable_tensors']
            self.assertTrue(any(n.startswith('head.') for n in changed))
            self.assertEqual(any(n.startswith('encoder.stem.') for n in changed), scope == 'full')
            self.assertEqual(any(n.startswith('encoder.stages.3.') for n in changed), scope != 'head-control')
            if scope == 'head-control':
                self.assertFalse(any(n.startswith('encoder.') for n in changed))

    def test_accumulation_matches_effective_batches_including_partial_tail(self):
        torch.manual_seed(42)
        model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, 2))
        reference = copy.deepcopy(model)
        images, targets = torch.rand(5, 3, 4, 4), torch.tensor([0, 1, 0, 1, 1])
        records = [(images[i], targets[i], f'id_{i}') for i in range(5)]
        loader = DataLoader(records, batch_size=2, shuffle=False)
        settings = {'label_smoothing': .1, 'accumulation_steps': 2,
                    'gradient_clip': 1e6, 'cuda_amp': False}
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        metrics = train_epoch(model, loader, optimizer, scaler, settings, torch.device('cpu'), 'accumulation test')
        optimizer = torch.optim.SGD(reference.parameters(), lr=.1)
        for selection in (slice(0, 4), slice(4, 5)):
            optimizer.zero_grad()
            nn.CrossEntropyLoss(label_smoothing=.1)(reference(images[selection]), targets[selection]).backward()
            optimizer.step()
        for actual, expected in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        self.assertEqual(metrics['optimizer_steps'], 2)
        self.assertEqual(metrics['amp_skipped_steps'], 0)


if __name__ == '__main__':
    unittest.main()
