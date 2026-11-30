"""Explicitly sourced ImageNet encoder and standalone checkpoint loading."""

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision.transforms import functional as F
from torchvision.models import ResNet50_Weights, resnet50

WEIGHT_NAME = 'ResNet50_Weights.IMAGENET1K_V2'


def baseline_weights(name):
    if name != WEIGHT_NAME:
        raise ValueError(f'Baseline requires explicit {WEIGHT_NAME}')
    return ResNet50_Weights.IMAGENET1K_V2


class WholeImageTransform:
    """Fit the complete RGB image into the model input and pad with the ImageNet mean."""

    def __init__(self, preset):
        self.size = preset.crop_size[0]
        self.mean = preset.mean
        self.std = preset.std
        self.fill = tuple(round(255 * channel) for channel in self.mean)

    def __call__(self, image):
        framed = ImageOps.pad(image, (self.size, self.size), method=Image.Resampling.BILINEAR,
                              color=self.fill, centering=(0.5, 0.5))
        return F.normalize(F.to_tensor(framed), self.mean, self.std)


def scene_transform(weights, policy):
    preset = weights.transforms()
    if policy == 'pretrained_weights_transforms':
        return preset
    if policy == 'whole_image_pad':
        return WholeImageTransform(preset)
    raise ValueError(f'Unknown scene preprocessing policy: {policy}')


class SceneClassifier(nn.Module):
    def __init__(self, num_classes, pretrained=False):
        super().__init__()
        self.encoder = resnet50(weights=baseline_weights(WEIGHT_NAME) if pretrained else None)
        dimensions = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        self.head = nn.Linear(dimensions, num_classes)

    def forward(self, images):
        return self.head(self.encoder(images))


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['architecture'] != 'resnet50':
        raise ValueError('Unsupported checkpoint architecture')
    classes = checkpoint['classes']
    if len(classes) != len(set(classes)):
        raise ValueError('Checkpoint has duplicate class labels')
    model = SceneClassifier(len(classes), pretrained=False)
    model.load_state_dict(checkpoint['state_dict'])
    model.to(device).eval()
    policy = checkpoint.get('config', {}).get('model', {}).get('preprocessing', 'pretrained_weights_transforms')
    transform = scene_transform(baseline_weights(checkpoint['pretrained_weights']), policy)
    return model, transform, checkpoint
