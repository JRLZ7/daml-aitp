"""Pinned ImageNet-only backbones; standalone reload never downloads weights."""

import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from .common import sha256


SOURCES = {
    'convnextv2_base.fcmae_ft_in22k_in1k_384': 'bea9dc139d5981aff6ce4d6d9690086e45ad8b56',
    'convnext_base.fb_in22k_ft_in1k': '67758fcbcf9f007ec7630bf8636b74a8f24e52a0',
    'deit3_base_patch16_384.fb_in22k_ft_in1k': 'fbeda0e6c195155f112433b11c7374d91e25d695',
}
TIMM_VERSION = '1.0.22'


def library():
    import timm
    if timm.__version__ != TIMM_VERSION:
        raise ValueError(f'This checkpoint recipe requires timm=={TIMM_VERSION}')
    return timm


def canonical(value):
    return json.loads(json.dumps(value))


def state_digest(module):
    """Hash all parameters and buffers, including names, shape and dtype."""
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(f'{name}|{value.dtype}|{tuple(value.shape)}'.encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


class TimmSceneClassifier(nn.Module):
    def __init__(self, identifier, model_config, num_classes):
        super().__init__()
        if identifier not in SOURCES:
            raise ValueError('Unsupported ImageNet checkpoint')
        architecture = identifier.split('.')[0]
        if model_config['architecture'] != architecture or model_config['num_classes'] != 1000:
            raise ValueError('Model configuration does not match the pinned ImageNet source')
        self.encoder = library().create_model(
            identifier, pretrained=False, pretrained_cfg=model_config['pretrained_cfg'])
        if self.encoder.num_features != model_config['num_features']:
            raise ValueError('Encoder feature dimensions differ from checkpoint configuration')
        self.encoder.reset_classifier(0)
        self.head = nn.Linear(self.encoder.num_features, num_classes)

    def forward(self, images):
        return self.head(self.encoder(images))


def input_policy(model):
    from timm.data import create_transform, resolve_model_data_config
    # Published test resolution/crop where provided; deterministic for both splits.
    data = canonical(resolve_model_data_config(model.encoder, use_test_size=True))
    transform = create_transform(**data, is_training=False)
    return transform, {'policy': 'timm_published_eval', 'timm_version': TIMM_VERSION,
                       'data_config': data}


def prepare_model(identifier, num_classes):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    revision = SOURCES[identifier]
    repo_id = f'timm/{identifier}'
    files = {name: Path(hf_hub_download(repo_id, name, revision=revision))
             for name in ('config.json', 'model.safetensors', 'README.md')}
    model_config = json.loads(files['config.json'].read_text())
    model = TimmSceneClassifier(identifier, model_config, num_classes)
    # Load the original 1000-way model strictly before removing its classifier.
    original = library().create_model(
        identifier, pretrained=False, pretrained_cfg=model_config['pretrained_cfg'])
    original.load_state_dict(load_file(str(files['model.safetensors'])), strict=True)
    original.reset_classifier(0)
    model.encoder.load_state_dict(original.state_dict(), strict=True)
    del original
    transform, preprocessing = input_policy(model)
    source = {
        'identifier': identifier, 'revision': revision,
        'url': f'https://huggingface.co/{repo_id}/blob/{revision}/model.safetensors',
        'documentation': f'https://huggingface.co/{repo_id}/blob/{revision}/README.md',
        'training_dataset': ('ImageNet-1k FCMAE pretraining; ImageNet-22k then ImageNet-1k fine-tuning'
                             if identifier == 'convnextv2_base.fcmae_ft_in22k_in1k_384' else
                             'ImageNet-22k pretraining; ImageNet-1k fine-tuning'),
        'sha256': sha256(files['model.safetensors']),
        'file_sha256': {name: sha256(path) for name, path in files.items()},
        'model_config': model_config, 'timm_version': TIMM_VERSION,
        'transforms': repr(transform), 'preprocessing': preprocessing,
    }
    return model, transform, preprocessing, source


def restore(checkpoint, device):
    identifier = checkpoint['pretrained_weights']
    source = checkpoint['pretrained_source']
    if (identifier not in SOURCES or source['identifier'] != identifier or
            source['revision'] != SOURCES[identifier]):
        raise ValueError('Checkpoint pretrained source differs from pinned ImageNet source')
    model = TimmSceneClassifier(identifier, source['model_config'], len(checkpoint['classes']))
    if checkpoint['architecture'] != source['model_config']['architecture']:
        raise ValueError('Checkpoint architecture mismatch')
    transform, expected = input_policy(model)
    if checkpoint['preprocessing'] != expected:
        raise ValueError('Saved preprocessing specification differs from supported implementation')
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.to(device).eval()
    return model, transform, checkpoint
