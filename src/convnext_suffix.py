"""Explicit cache boundary and trainable suffix for the existing ConvNeXt."""

import numpy as np
import torch
from torch import nn

from .finetune import cached_logits, frozen_prefix


def validate_blocks(encoder, count):
    if type(count) is not int or not 0 <= count <= len(encoder.stages[2].blocks):
        raise ValueError('Invalid number of trainable stage2 blocks')


def prefix_for_suffix(encoder, count=0):
    validate_blocks(encoder, count)
    if count == 0:
        return frozen_prefix(encoder)
    stage = encoder.stages[2]
    return nn.Sequential(encoder.stem, *list(encoder.stages.children())[:2],
                         stage.downsample, *list(stage.blocks.children())[:-count])


def suffix_logits(model, activations, count=0):
    if count:
        for block in list(model.encoder.stages[2].blocks.children())[-count:]:
            activations = block(activations)
    return cached_logits(model, activations)


def configure_suffix(model, count=0):
    validate_blocks(model.encoder, count)
    model.eval().requires_grad_(False)
    if count:
        for block in list(model.encoder.stages[2].blocks.children())[-count:]:
            block.requires_grad_(True)
    model.encoder.stages[3].requires_grad_(True)
    model.head.requires_grad_(True)
    return [name for name, parameter in model.named_parameters() if parameter.requires_grad]


@torch.inference_mode()
def evaluate_suffix(model, loader, device, count=0):
    model.eval()
    predictions, targets = [], []
    for activations, labels in loader:
        predictions.append(suffix_logits(model, activations.to(device), count).softmax(1).cpu().numpy())
        targets.append(labels.numpy())
    return np.concatenate(predictions), np.concatenate(targets)
