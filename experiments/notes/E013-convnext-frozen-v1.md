# E013-convnext-frozen-v1

Date: 2026-11-30. Decision: D-E013. Status: predeclared, not yet measured.
Execution: Codex on Jason's local machine, at Jason's request. Jason chose the
stronger-backbone experiment; Codex implements and executes it. No other member
contribution is inferred. AI assistance must be disclosed in the final package.

Hypothesis: a stronger ImageNet-only pretrained encoder improves over frozen
ResNet50 (E001: 829/1066). Checkpoint: `convnext_base.fb_in22k_ft_in1k`, immutable revision pinned in
src/timm_models.py; official model-card provenance is ImageNet-22k -> ImageNet-1k.
Source: https://huggingface.co/timm/convnext_base.fb_in22k_ft_in1k

Use existing shared split (4261 fitting/1066 validation), classes.csv order,
seed42. No test fitting, inference, manual labeling, or Kaggle upload. Encoder
fully frozen/eval; no augmentation; source model's published deterministic test
transforms (including test resolution/crop where supplied). This changes
architecture, pretraining data, and preprocessing together, so the result is a
comparison of complete pretrained setups, not an architecture-only effect.

Train a fresh CPU linear head with the E001 recipe: AdamW lr0.001, decay0.0001,
batch128, 30 fixed epochs. Select best validation accuracy, earliest epoch on
ties. Extraction batch16, MPS, num_workers0; CPU threads4. No grid/epoch
extension in response to scores. Save features, full standalone weights,
source hashes, exact transforms, environment, per-epoch curves and aligned
validation probabilities. Require unchanged encoder-state digest and full-image
saved-checkpoint validation reproduction. Compare paired errors with E001.

The paired screen also includes the other predeclared E013 backbone; both run
regardless of the first model's accuracy. A failed run retains a failure record;
resource-only adjustments need a new note/config/ID. Future fine-tuning,
ensembling, or confirmation are separate experiments.

## Measured outcome — 2026-11-30

Completed all 30 epochs; selected epoch 9 by predeclared rule: **947/1066 =
88.8368%**, validation CE0.379715, fitting 99.5306%. Total 4.6964minutes including
checkpoint setup/download; feature extraction 244.91s and head fitting 0.77s.
Source commit e243491; clean worktree at launch. The verification helper was
added in b0686d0 while extraction ran; training source/config remained unchanged.

Versus E001: corrected 158 errors, regressed 40, net+118 (+11.0694percentage points).
235 predicted-label disagreements. Descriptive paired bootstrap95% delta
[+8.6304,+13.6961]percentage points; not corrected for validation reuse/selection.
Architecture, ImageNet pretraining, and input policy all differ from E001.
Do not attribute this whole gain to architecture alone or promise a Kaggle score.

All encoder parameters/buffers have the same initial/final SHA256 digest.
Independent full-image saved-checkpoint evaluation (batch 32 versus extraction 16)
reproduced all 1,066 labels; max probability difference
9e-07. Saved checkpoint SHA256:
`ca262189a9e4af966bc24420ad4168b468913e93f1926963cb3d1fa5805eced7`.
Local model: `outputs/E013-convnext-frozen-v1/best.pt`; compact tracked evidence under
`experiments/metrics/E013-backbones-v1/E013-convnext-frozen-v1/`.

Keep this as the strongest measured candidate so far; finish the already-planned
DeiT screen before choosing the next experiment. No test inference/Kaggle upload.
Codex wrote/executed this code and analysis under Jason's direction; teammates
must review/understand the implementation and retain AI disclosure.
