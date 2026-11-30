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
ties. Extraction batch 8, MPS, num_workers0; CPU threads4. No grid/epoch
extension in response to scores. Save features, full standalone weights,
source hashes, exact transforms, environment, per-epoch curves and aligned
validation probabilities. Require unchanged encoder-state digest and full-image
saved-checkpoint validation reproduction. Compare paired errors with E001.

The paired screen also includes the other predeclared E013 backbone; both run
regardless of the first model's accuracy. A failed run retains a failure record;
resource-only adjustments need a new note/config/ID. Future fine-tuning,
ensembling, or confirmation are separate experiments.

## Measured outcome — 2026-11-30

Completed all 30 epochs; selected epoch 18 by predeclared rule: **924/1066 =
86.6792%**, validation CE0.459228, fitting 99.6245%. Total 7.0476minutes,
feature extraction 417.85s, head fitting 0.66s. Source commit
`a7c2d452b0cdebfd3c316cdd69482fc20dbdff68`; clean worktree at launch.
The same frozen-feature/linear-head training implementation was used in both
E013 runs; intervening commits added verification, batch-size CLI options and
ConvNeXt's results/docs, without changing the training recipe.

DeiT versus ConvNeXt: corrected 46/regressed 69, net -23 (-2.1576percentage points),
136 predicted-label disagreements. Descriptive paired bootstrap95% delta
[-4.1276,-0.2814]percentage points, uncorrected for validation reuse/selection.
Both outperform E001; keep ConvNeXt as the strongest measured single model.
Error differences justify a separately predeclared ensemble experiment; they
are not evidence that probability averaging will improve accuracy.

All encoder parameters/buffers retain their initial SHA256 digest. Independent
full-image reload (batch 8) reproduces all 1,066 validation labels; maximum
probability difference 4.4e-06.
Checkpoint SHA256:
`7f2a4cfc497882e08cfa2a4e493f21891ff600bae7c10effe3cc4e15c139cd03`.
Local weights: `outputs/E013-deit3-frozen-v1/best.pt`; compact tracked evidence under
`experiments/metrics/E013-backbones-v1/`. Architecture, pretraining and input
policies differ from E001; no isolated architecture-effect claim.

No test inference, Kaggle upload, fine-tuning, ensemble or fresh-split confirmation
was performed. Codex implemented/executed both runs under Jason's direction;
retain AI disclosure and team review/understanding. Full probability CSVs,
features and standalone weights remain ignored locally; compact Git CSVs contain
only labels/confidence. Reviewers need the local weights or a team-accessible
asset link to regenerate predictions.
