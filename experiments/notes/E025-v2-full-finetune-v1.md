# E025 — ConvNeXt V2 full encoder adaptation

Date: 2026-12-03. Predeclared before training scores. Codex executes under Jason's
request for an aggressive accuracy improvement. This continues the accuracy PR;
existing S002/S003 remain intact. No cloud/GPU purchase or Kaggle upload.

Hypothesis: fitting the actual image representation can outperform frozen heads.
Start from E021 original-fold checkpoint, never S003 (which saw all labels).
Source SHA256 b0884764da64382568404e178c1118c9f0d5c8e8c5e4e03b8da886bad2e7204a.
Keep shared 4261/1066 split/class order and pinned ImageNet-only source.

Matched two conditions, both reset to exact E021 parent: augmented head-control
and full encoder adaptation. Three fixed epochs, seed42, AdamW head1e-4,
backbone1e-5, weight_decay.01 (no decay norm/bias), smoothing.1, gradient clip1,
cosine multiplier1 to.1. Microbatch4, accumulate8 (effective32, final tail
normalized by actual size). Encoder eval mode suppresses stochastic layers;
gradients update full parameters only in treatment. No new grid or epoch extension.

Train RRC224 (scale.7–1, ratio.8–1.25), flip.5, mild same E016 jitter.
Validation retains the published full-image 384 squash transform. The lower
training resolution reduces Mac backward cost; both conditions have it, so
the adaptation comparison controls for it. Same actual per-ID/epoch augmentation
hashes and shuffled order required in both arms. Full-source checkpoint/policy
unchanged for validation. Initial full validation must reproduce E021964 correct.

Diagnostic first: 16+16 real-image one-epoch smoke, not an accuracy experiment.
If full-backprop diagnostics fail memory, record failure and reserve a new
last-stage run/config rather than silently relabeling the method. Report timing;
no inference about full-epoch accuracy from diagnostic rows. Mac must stay awake.

Select earliest maximum validation accuracy among only three declared epochs.
Require all frozen head-control tensors unchanged, treatment encoder changed,
finite loss, expected optimizer steps, matching inputs, independent full-image
reload for both saved heads. Report parent/control/treatment paired outcomes and
all epochs including negative results. Confirmation, all-data refit and test
predictions require separate recorded decisions; do not promote automatically
from a small original-fold gain. CUDA/AMP remain unverified until actually run.

## Battery interruption — 2026-12-03

User asked to finish the current test and stop for battery. Stopped by SIGINT
immediately after first control-epoch validation/checkpoint, during the first
forward batch of epoch2 before a new optimizer update. Saved epoch1 weights and
validation artifacts are complete. Control epoch1:950/1066 (89.1182%), below
parent964. This is an incomplete three-epoch comparison, not a selected final
result. Full treatment never started; no gain or model promotion. Registry
status failed denotes deliberate user interruption, not a numerical failure.
All1066 saved head/cache labels reproduce on CPU, encoder still frozen; no new
independent full-image reload was run for this interrupted checkpoint.

Earlier16+16 diagnostic completed full-network real-image backpropagation and
independent saved-weight image checks for both arms, matching augmentation
hashes and actual parameter changes. Diagnostic scores are not accuracy evidence.
31 unit tests passed. Source3075f02, clean at launch. Codex implemented/executed.
Resume only when charged, reserve new IDs/notes and rerun both arms from E021;
optimizer state is not saved, so model-only continuation is a different trajectory.
S003 unchanged; no test inference or upload in this work.
