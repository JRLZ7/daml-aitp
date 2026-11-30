# E003-convnext-s42

Planned 2026-11-21. Jason requested the encoder comparison. Codex owns implementation, execution and verification. Decision D-E003.

1. Use the shared loader, 4,261 fitting IDs, 1,066 validation IDs and classes.csv order. Freeze torchvision ConvNeXt_Tiny_Weights.IMAGENET1K_V1, retain its final normalization and pool, and train a new 768-to-67 linear head. Record the official URL and SHA-256.
2. Match E001's bilinear short-side resize to 232, 224 center crop and ImageNet normalization. Cache one deterministic view per fitting/validation image. Use seed 42, AdamW at 0.001, weight decay 0.0001, batches of 128 and 30 epochs. Select highest validation accuracy, breaking ties at the earliest epoch.
3. Compare accuracy and paired fixes/losses with E001-windows-20261121-152744 and E004-windows-whole-image. Count correct predictions among images both ResNet-50 views misclassify. Also report the same overlap for E001 and Spencer's historical low-LR ResNet-18. Join on unique validation IDs and verify truth throughout.
4. Reload the selected checkpoint and reproduce validation predictions from images. Save the per-ID comparison, config, metrics and history. A standalone gain or recovery of shared errors motivates a separate confirmation or ensemble trial. Keep the confirmed E007/E008 recipe until a direct comparison on additional validation IDs supports replacing it.

## Reproduce on Windows

From the project root with the project environment active, use the commands below. For another training run, reserve a fresh run ID and note first, then substitute the new ID throughout. The two ResNet-50 prediction files come from the named local runs. Spencer's ResNet-18 predictions are tracked in Git.

```powershell
$env:TORCH_HOME = Join-Path (Get-Location) 'outputs/.torch'
$run = 'outputs/E003-convnext-s42'
python -m src.train --config configs/e003.yaml --run-id E003-convnext-s42 --owner Codex --device cpu
python -m src.evaluate --checkpoint "$run/best.pt" --output-dir "$run/reload" --device cpu
python -m src.compare_e003 --run $run --center outputs/E001-windows-20261121-152744/val_predictions.csv --whole outputs/E004-windows-whole-image/val_predictions.csv --historical experiments/metrics/spencer-original/resnet18_low_lr_validation_predictions.csv --replay "$run/reload/val_predictions.csv" --output experiments/metrics/E003-convnext-s42
```

## Measured outcome

E003 selected epoch 17 and classified 874/1,066 correctly (81.99%) in 4.43 minutes of CPU training including feature extraction. Compared with E001 (829 correct), it fixed 102 and lost 57, gaining 45 images or 4.22 percentage points. Compared with E004 (818 correct), it fixed 110 and lost 54. Of the 180 images both ResNet-50 views missed, ConvNeXt recovered 62 (34.4%). For E001 and the historical low-LR ResNet-18, it recovered 63 of their 183 shared errors.

The confirmed ResNet ensemble scored 845 on these same development IDs. E003 scored 29 more here. Epoch selection used this validation set, so confirm the fixed epoch-17 recipe on the E007/E008 confirmation split before changing the preferred submission. These results apply to the pretrained encoder plus its matching linear head. The experiment cannot distinguish architecture effects from pretraining effects.

Codex ran the protocol, replayed the saved checkpoint from images (all 1,066 labels matched), verified all 180 retained encoder tensors against the official source and checked alignment with all three reference files. The recorded run commit was clean. Fourteen of 15 repository tests passed. The existing notebook-source test failed on generated widget metadata in the upstream notebooks. See the [comparison](../metrics/E003-convnext-s42/comparison.json), [per-image predictions](../metrics/E003-convnext-s42/paired_predictions.csv) and [metrics](../metrics/E003-convnext-s42/metrics.json).
