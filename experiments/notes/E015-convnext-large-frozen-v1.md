# E015-convnext-large-frozen-v1

Date: 2026-11-30. Decision: D-E015. Status: predeclared, not yet measured.
Jason authorized these next experiments. Codex implements and executes them on
Jason's Mac; no unobserved member contributions are assigned. Retain AI disclosure
and review/understand submitted code.

Hypothesis: frozen ConvNeXt-Large improves over frozen ConvNeXt-Base.
Use convnext_large.fb_in22k_ft_in1k, pinned revision
dc2e53fad264aa1fb4e5940e0d1c9b79ac6e0854. Model card documents ImageNet-22k
pretraining then ImageNet-1k adaptation by the original paper authors:
https://huggingface.co/timm/convnext_large.fb_in22k_ft_in1k
No scene-trained checkpoint or external scene labels.

Use the same published 288-pixel deterministic test transforms, shared split,
seed42 and E013/E001 head recipe: frozen/eval encoder, no augmentation,
CPU linear head, AdamW lr0.001 decay0.0001, batch128, 30 fixed epochs,
maximum validation accuracy with earliest tie. Extraction batch 8, MPS,
workers0, CPU threads4. Compare to Base and the fixed E014 ensemble descriptively.
Large uses a wider encoder and 1536-dimensional features versus Base 1024;
this tests the whole larger pretrained representation, not parameter count alone.
No learning-rate/regularization/resolution sweep, extra epochs, fine-tuning or
new Large-based ensemble in this run. Save source/config/model-card hashes,
features, full standalone weights, environment and probability CSV.
Require unchanged encoder digests and full-image saved-checkpoint verification.
Negative/failed outcomes remain recorded; resource changes require a new run ID.

Use the existing 4,261 fitting/1,066 validation IDs and classes.csv order. No test
fitting, manual test labeling, Kaggle upload or new-split confirmation. Both
experiments run regardless of the first score; do not expand settings afterward.
