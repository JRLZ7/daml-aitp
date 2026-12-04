"""Exact checkpoint identities requested for the time-bounded architecture screen."""

REQUESTED = [
    ('convnext', 'ConvNeXt V1', 'convnext_base.fb_in22k_ft_in1k'),
    ('swinv2', 'Swin Transformer V2', 'swinv2_base_window8_256.ms_in1k'),
    ('efficientnetv2', 'EfficientNetV2', 'tf_efficientnetv2_m.in21k_ft_in1k'),
    ('maxvit', 'MaxViT', 'maxvit_base_tf_224.in1k'),
    ('deit224', 'DeiT III 224', 'deit3_base_patch16_224.fb_in1k'),
    ('coatnet', 'CoAtNet', 'coatnet_1_rw_224.sw_in1k'),
    ('vit', 'Vision Transformer', 'vit_base_patch16_224.augreg_in21k_ft_in1k'),
    ('beit', 'BEiT', 'beit_base_patch16_224.in22k_ft_in22k_in1k'),
    ('efficientnet', 'EfficientNet V1', 'tf_efficientnet_b4.in1k'),
    ('resnet', 'ResNet', 'resnet50.a1_in1k'),
    ('resnext', 'ResNeXt', 'resnext101_32x8d.tv_in1k'),
    ('regnet', 'RegNet', 'regnety_160.sw_in1k'),
    ('densenet', 'DenseNet', 'densenet201.tv_in1k'),
    ('inception', 'InceptionV3', 'inception_v3.tv_in1k'),
    ('mobilenet', 'MobileNetV4', 'mobilenetv4_conv_small.e2400_r224_in1k'),
    ('efficientformer', 'EfficientFormer V2', 'efficientformerv2_s2.snap_dist_in1k'),
    ('repvit', 'RepViT', 'repvit_m2_3.dist_in1k'),
    ('poolformer', 'PoolFormer', 'poolformer_m48.sail_in1k'),
    ('shufflenet', 'ShuffleNetV2', 'shufflenet_v2_x1_0'),
    ('vgg', 'VGG', 'vgg16.tv_in1k'),
]

# Explicitly authorized by the user on 2026-12-03; retain original identities above.
AUTHORIZED_SUBSTITUTIONS = {
    'regnety_160.sw_in1k': 'regnety_160.deit_in1k',
    'repvit_m2_3.dist_in1k': 'repvit_m2_3.dist_450e_in1k',
}
