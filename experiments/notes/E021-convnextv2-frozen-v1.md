# E021 — frozen ConvNeXt V2 Base

Date: 2026-12-03. Decision D-E021. Status: predeclared, not yet measured.
Codex executes under Jason's request to keep improving accuracy locally while
teammates have a separate CUDA fine-tuning handoff. No unobserved member credit.

Exact checkpoint: convnextv2_base.fcmae_ft_in22k_in1k_384, revision
bea9dc139d5981aff6ce4d6d9690086e45ad8b56. Official timm model card documents
ImageNet-1k FCMAE pretraining followed by ImageNet-22k then ImageNet-1k adaptation:
https://huggingface.co/timm/convnextv2_base.fcmae_ft_in22k_in1k_384
Original code: https://github.com/facebookresearch/ConvNeXt-V2
Checkpoint license: cc-by-nc-4.0; record pinned source files/hashes and license.
No Places/SUN/Indoor67 pretrained checkpoint or external scene labels.

Compare a complete pretrained setup against E013: architecture/representation,
pretraining objective, resolution and published preprocessing change together.
Published 384 input policy is **squash**: the whole image is resized 384x384, not
aspect-preserving center cropping. Do not claim an isolated architecture effect.
Same shared 4261/1066 split/class order and seed 42. Encoder fully frozen/eval,
no augmentation or fine-tuning. Same CPU linear-head recipe: 30 fixed epochs,
AdamW lr 0.001 decay 0.0001, batch 128; max validation accuracy, earliest tie.
Extraction batch 8 on MPS, workers 0, CPU threads 4. No grid, epoch extension,
V2-based ensemble or new TTA policy in this run. Native source transforms must
be serialized and reused by inference.

Save full checkpoint, source/config/model-card hashes, environment, feature cache,
history and full validation probabilities/per-class metrics. Require unchanged
encoder state digest and independent full-image saved-checkpoint prediction
reproduction. Record paired changes with E013 and current view recipes.
No test inference or Kaggle upload. Negative results remain part of the record.
This run is predeclared before observing the ten-view scores and runs regardless
of them. E020 confirmation applies only to its original E017–E019 factorial;
any V2 confirmation needs its own predeclared note and epoch lock.
