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

## Outcome — 2026-12-03

Completed: 964/1,066 (90.4315%) at epoch 27 of 30, versus E013 947/1,066
(88.8368%). This adds 17 correct images (+1.5947 percentage points).
Paired changes: corrected 55, regressed 38.
The augmented ten-view candidate had 957 correct; this single-view model has 964.
Architecture, pretraining and 384 squash preprocessing changed together; this
does not isolate one cause. Encoder digest unchanged. Saved checkpoint independently
re-encoded all 1,066 validation images with matching labels/probabilities within
tolerance. Frozen feature extraction took 655.8 seconds; head fitting 0.75 seconds.

Source d653456ec3a6bfe152ca34e5c8a18b7c1a11df16, clean at launch.
Checkpoint SHA256: b0884764da64382568404e178c1118c9f0d5c8e8c5e4e03b8da886bad2e7204a.
Codex implemented and executed this experiment under Jason's direction.
No test inference or upload. Run the already declared E022 seed1337 comparison,
locking 27 epochs before its scores are known. Shared validation selection and
overlapping confirmation data do not establish an unbiased test accuracy.
