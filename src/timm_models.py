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
    'convnextv2_base.fcmae_ft_in22k_in1k': '9e250ed8f88b436472d2b24af26f82a8aa8c719d',
}
TRAINING_DATASETS = {
    'convnextv2_base.fcmae_ft_in22k_in1k_384': 'ImageNet-1k FCMAE pretraining; ImageNet-22k then ImageNet-1k fine-tuning',
    'convnext_base.fb_in22k_ft_in1k': 'ImageNet-22k pretraining; ImageNet-1k fine-tuning',
    'deit3_base_patch16_384.fb_in22k_ft_in1k': 'ImageNet-22k pretraining; ImageNet-1k fine-tuning',
    'convnextv2_base.fcmae_ft_in22k_in1k': 'ImageNet-1k FCMAE pretraining; ImageNet-22k then ImageNet-1k fine-tuning',
}
SOURCE_DETAILS = {}
_catalog = Path(__file__).resolve().parents[1] / 'configs/backbone_sources.json'
if _catalog.is_file():
    for _entry in json.loads(_catalog.read_text(encoding='utf-8')):
        if _entry.get('backend') != 'timm' or _entry.get('status') != 'approved':
            continue
        _identifier = _entry['identifier']
        if _identifier in SOURCES and SOURCES[_identifier] != _entry['revision']:
            raise ValueError('Catalog may not replace an existing pinned source revision')
        SOURCES[_identifier] = _entry['revision']
        TRAINING_DATASETS[_identifier] = _entry['training_dataset']
        SOURCE_DETAILS[_identifier] = _entry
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


class DinoSceneFeatures(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, images):
        layers = self.backbone.get_intermediate_layers(images, n=4, return_prefix_tokens=True, norm=True)
        class_tokens = [tokens[:, 0] for _, tokens in layers]
        final_patches = layers[-1][0].mean(1)
        return torch.cat([*class_tokens, final_patches], dim=1)


class TimmSceneClassifier(nn.Module):
    def __init__(self, identifier, model_config, num_classes):
        super().__init__()
        if identifier not in SOURCES:
            raise ValueError('Unsupported ImageNet checkpoint')
        architecture = identifier.split('.')[0]
        source_classes = SOURCE_DETAILS.get(identifier, {}).get('source_classes', 1000)
        if (model_config['architecture'] != architecture or model_config['num_classes'] != source_classes or
                model_config['pretrained_cfg'].get('num_classes', source_classes) != source_classes):
            raise ValueError('Model configuration does not match the pinned ImageNet source')
        model_args = model_config.get('model_args', {})
        if {'pretrained', 'pretrained_cfg', 'checkpoint_path', 'cache_dir'} & set(model_args):
            raise ValueError('Model arguments may not override offline/source loading')
        self.encoder = library().create_model(
            identifier, pretrained=False, pretrained_cfg=model_config['pretrained_cfg'], **model_args)
        feature_size = self.encoder.num_features
        if architecture in ('mobilenetv4_conv_small', 'vgg16'):
            # These retain a pretrained projection between the convolutional
            # features and the final ImageNet classifier.
            feature_size = self.encoder.get_classifier().in_features
        if model_config['num_features'] not in (self.encoder.num_features, feature_size):
            raise ValueError('Encoder feature dimensions differ from checkpoint configuration')
        self.encoder.reset_classifier(0)
        if identifier == 'vit_small_patch8_224.dino':
            self.encoder = DinoSceneFeatures(self.encoder)
            feature_size *= 5
        self.head = nn.Linear(feature_size, num_classes)

    def pretrained_backbone(self):
        return self.encoder.backbone if isinstance(self.encoder, DinoSceneFeatures) else self.encoder

    def forward(self, images):
        return self.head(self.encoder(images))


def input_policy(model):
    from timm.data import create_transform, resolve_model_data_config
    # Published test resolution/crop where provided; deterministic for both splits.
    data = canonical(resolve_model_data_config(model.pretrained_backbone(), use_test_size=True))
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
    expected_hashes = SOURCE_DETAILS.get(identifier, {}).get('file_sha256', {})
    for name in ('config.json', 'README.md', 'model.safetensors'):
        if name in expected_hashes and sha256(files[name]) != expected_hashes[name]:
            raise ValueError(f'Pinned {name} differs from audited source hash')
    model = TimmSceneClassifier(identifier, model_config, num_classes)
    # Load the original source classifier strictly before removing it.
    original_args = dict(model_config.get('model_args', {}))
    if model_config['num_classes'] != 1000:
        original_args['num_classes'] = model_config['num_classes']
    original = library().create_model(
        identifier, pretrained=False, pretrained_cfg=model_config['pretrained_cfg'],
        **original_args)
    state = load_file(str(files['model.safetensors']))
    compatibility = 'none'
    if identifier.startswith('swinv2_'):
        from timm.models.swin_transformer_v2 import checkpoint_filter_fn
        state = checkpoint_filter_fn(state, original)
        compatibility = 'timm.models.swin_transformer_v2.checkpoint_filter_fn'
    elif identifier == 'swin_large_patch4_window7_224.ms_in22k_ft_in1k':
        from timm.models.swin_transformer import checkpoint_filter_fn
        filtered = checkpoint_filter_fn(state, original)
        removed = state.keys()-filtered.keys()
        if (any(not name.endswith(('relative_position_index', 'attn_mask')) for name in removed) or
                any(name not in state or state[name] is not value for name, value in filtered.items())):
            raise ValueError('Swin Large checkpoint filtering changed more than regenerated buffers')
        state = filtered
        compatibility = 'timm.models.swin_transformer.checkpoint_filter_fn (regenerated buffers only)'
    original.load_state_dict(state, strict=True)
    original.reset_classifier(0)
    model.pretrained_backbone().load_state_dict(original.state_dict(), strict=True)
    del original
    transform, preprocessing = input_policy(model)
    source = {
        'identifier': identifier, 'revision': revision,
        'url': f'https://huggingface.co/{repo_id}/blob/{revision}/model.safetensors',
        'documentation': f'https://huggingface.co/{repo_id}/blob/{revision}/README.md',
        'training_dataset': TRAINING_DATASETS[identifier],
        'sha256': sha256(files['model.safetensors']),
        'file_sha256': {name: sha256(path) for name, path in files.items()},
        'model_config': model_config, 'timm_version': TIMM_VERSION,
        'checkpoint_filter': compatibility,
        'transforms': repr(transform), 'preprocessing': preprocessing,
    }
    if isinstance(model.encoder, DinoSceneFeatures):
        source['feature_policy'] = 'four normalized class tokens plus final mean patch token'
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
