# E013-deit3-frozen-v1

Date: 2026-11-30. Decision: D-E013. Status: predeclared, not yet measured.
Execution: Codex on Jason's local machine, at Jason's request. Jason chose the
stronger-backbone experiment; Codex implements and executes it. No other member
contribution is inferred. AI assistance must be disclosed in the final package.

Hypothesis: a stronger ImageNet-only pretrained encoder improves over frozen
ResNet50 (E001: 829/1066). Checkpoint: `deit3_base_patch16_384.fb_in22k_ft_in1k`, immutable revision pinned in
src/timm_models.py; official model-card provenance is ImageNet-22k -> ImageNet-1k.
Source: https://huggingface.co/timm/deit3_base_patch16_384.fb_in22k_ft_in1k

Use existing shared split (4261 fitting/1066 validation), classes.csv order,
seed42. No test fitting, inference, manual labeling, or Kaggle upload. Encoder
fully frozen/eval; no augmentation; source model's published deterministic test
transforms (including test resolution/crop where supplied). This changes
architecture, pretraining data, and preprocessing together, so the result is a
comparison of complete pretrained setups, not an architecture-only effect.

Train a fresh CPU linear head with the E001 recipe: AdamW lr0.001, decay0.0001,
batch128, 30 fixed epochs. Select best validation accuracy, earliest epoch on
ties. Extraction batch8, MPS, num_workers0; CPU threads4. No grid/epoch
extension in response to scores. Save features, full standalone weights,
source hashes, exact transforms, environment, per-epoch curves and aligned
validation probabilities. Require unchanged encoder-state digest and full-image
saved-checkpoint validation reproduction. Compare paired errors with E001.

The paired screen also includes the other predeclared E013 backbone; both run
regardless of the first model's accuracy. A failed run retains a failure record;
resource-only adjustments need a new note/config/ID. Future fine-tuning,
ensembling, or confirmation are separate experiments.
