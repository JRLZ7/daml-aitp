# E003-convnext-s42

Planned 2026-11-21. Jason requested the encoder comparison. Codex owns implementation, execution and verification. Decision D-E003.

1. Use the shared loader, 4,261 fitting IDs, 1,066 validation IDs and classes.csv order. Freeze torchvision ConvNeXt_Tiny_Weights.IMAGENET1K_V1, retain its final normalization and pool, and train a new 768-to-67 linear head. Record the official URL and SHA-256.
2. Match E001's bilinear short-side resize to 232, 224 center crop and ImageNet normalization. Cache one deterministic view per fitting/validation image. Use seed 42, AdamW at 0.001, weight decay 0.0001, batches of 128 and 30 epochs. Select highest validation accuracy, breaking ties at the earliest epoch.
3. Compare accuracy and paired fixes/losses with E001-windows-20261121-152744 and E004-windows-whole-image. Count correct predictions among images both ResNet-50 views misclassify. Also report the same overlap for E001 and Spencer's historical low-LR ResNet-18. Join on unique validation IDs and verify truth throughout.
4. Reload the selected checkpoint and reproduce validation predictions from images. Save the per-ID comparison, config, metrics and history. A standalone gain or recovery of shared errors motivates a separate confirmation or ensemble trial. Keep the confirmed E007/E008 recipe until a direct comparison on additional validation IDs supports replacing it.

Run from the project root with python -m src.train --config configs/e003.yaml --run-id E003-convnext-s42 --owner Codex . For a repeat, reserve a fresh run ID and note first.
