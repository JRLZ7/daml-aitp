"""Explicit ImageNet-1k ShuffleNet source and offline restoration."""

from pathlib import Path

import torch
from torch import nn
from torchvision.models import ShuffleNet_V2_X1_0_Weights, shufflenet_v2_x1_0

from .common import sha256
from .preprocessing import make_preprocessing, preprocessing_from_checkpoint

IDENTIFIER = 'ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1'


class ShuffleSceneClassifier(nn.Module):
    def __init__(self, num_classes, pretrained=False):
        super().__init__()
        weights = ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1 if pretrained else None
        self.encoder = shufflenet_v2_x1_0(weights=weights)
        dimensions = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        self.head = nn.Linear(dimensions, num_classes)

    def forward(self, images):
        return self.head(self.encoder(images))


def prepare_model(identifier, num_classes):
    if identifier != IDENTIFIER:
        raise ValueError('ShuffleNet requires its explicit ImageNet-1k V1 weights')
    weights = ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1
    model = ShuffleSceneClassifier(num_classes, pretrained=True)
    transform, policy = make_preprocessing('pretrained_weights_transforms', weights)
    downloaded = Path(torch.hub.get_dir()) / 'checkpoints' / Path(weights.url).name
    source = {'identifier': IDENTIFIER, 'url': weights.url, 'training_dataset': 'ImageNet-1k',
              'sha256': sha256(downloaded), 'preprocessing': policy, 'transforms': repr(transform),
              'documentation': 'https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.shufflenet_v2_x1_0.html'}
    return model, transform, policy, source


def restore(checkpoint, device):
    weights = ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1
    if (checkpoint['architecture'] != 'shufflenet_v2_x1_0' or checkpoint['pretrained_weights'] != IDENTIFIER or
            checkpoint['pretrained_source']['url'] != weights.url):
        raise ValueError('ShuffleNet source or architecture differs')
    transform = preprocessing_from_checkpoint(checkpoint, weights)
    model = ShuffleSceneClassifier(len(checkpoint['classes']))
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.to(device).eval()
    return model, transform, checkpoint
