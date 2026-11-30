import copy
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.finetune import check_frozen_state, configure_trainable_scope, train_epoch


class TinySceneModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential()
        self.encoder.add_module('stem', nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4), nn.ReLU()))
        self.encoder.add_module('layer4', nn.Sequential(nn.Conv2d(4, 4, 1), nn.BatchNorm2d(4),
                                                       nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten()))
        self.head = nn.Linear(4, 3)

    def forward(self, images):
        return self.head(self.encoder(images))


class FineTuningTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.data = list(zip(torch.randn(8, 3, 8, 8), torch.tensor([0, 1, 2, 0, 1, 2, 0, 1]),
                             [f'id-{i}' for i in range(8)]))

    def test_only_requested_parameters_update_and_all_batchnorm_buffers_stay_frozen(self):
        for adapt in (False, True):
            with self.subTest(adapt_layer4=adapt):
                model = TinySceneModel()
                before = copy.deepcopy(model.state_dict())
                groups = configure_trainable_scope(model, adapt, 1e-3, 1e-3)
                names = {name for name, p in model.named_parameters() if p.requires_grad}
                optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
                loader = DataLoader(self.data, batch_size=2, shuffle=False)
                train_epoch(model, loader, optimizer, torch.device('cpu'), 'Unit test')
                verified = check_frozen_state(model, before, names)
                self.assertTrue(any(n.startswith('head.') for n in verified['changed_trainable_tensors']))
                self.assertEqual(any(n.startswith('encoder.layer4.') for n in
                                         verified['changed_trainable_tensors']), adapt)
                self.assertTrue(all(not module.training for module in model.modules()
                                    if isinstance(module, nn.BatchNorm2d)))
                self.assertIsNone(model.encoder.stem[0].weight.grad)
                self.assertEqual(len(groups), 2 if adapt else 1)

    def test_accidental_frozen_buffer_update_is_detected(self):
        model = TinySceneModel()
        before = copy.deepcopy(model.state_dict())
        configure_trainable_scope(model, True, 1e-4, 1e-5)
        names = {name for name, p in model.named_parameters() if p.requires_grad}
        model.encoder.layer4[1].running_mean.add_(1.)
        with self.assertRaisesRegex(ValueError, 'Frozen parameter or buffer'):
            check_frozen_state(model, before, names)

    def test_identically_seeded_loaders_have_identical_training_order(self):
        order = []
        for adapt in (False, True):
            model = TinySceneModel()
            groups = configure_trainable_scope(model, adapt, 1e-4, 1e-5)
            loader = DataLoader(self.data, batch_size=2, shuffle=True,
                                generator=torch.Generator().manual_seed(42))
            result = train_epoch(model, loader, torch.optim.AdamW(groups), torch.device('cpu'), 'Order test')
            order.append(result['train_order_sha256'])
        self.assertEqual(order[0], order[1])


if __name__ == '__main__':
    unittest.main()
