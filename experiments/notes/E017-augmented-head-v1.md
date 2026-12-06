# E017-augmented-head-v1

Date: 2026-12-03. Decision D-E017-E019. Status: predeclared; not yet measured.
Jason authorized continued local accuracy work while the independent GPU E016
handoff remains available. Codex implements and executes this suite on Jason's
Mac; no unobserved teammate training contribution is assigned.

Train a fresh head from original plus two deterministic augmented fitting views. Every epoch samples one of the three views for each fitting image; the number of images and optimizer steps matches the control.

The suite is a fixed 2x2 comparison of head training (original/augmented) and
inference (original/ten-view), with a fresh reproducibility control. Run all
conditions, including negatives, without weight/temperature/view/epoch grids.
Shared ImageNet-only ConvNeXt-Base encoder is fully frozen, with before/after
state digests. Pin E013 trained checkpoint and feature-cache checksums in YAML.
Use committed 4,261 fitting/1,066 validation IDs and classes.csv order. Check cached
IDs/labels against manifests. No validation/test rows enter classifier fitting.

Original and augmented heads both start from seed 42 random initialization,
AdamW LR 0.001 decay 0.0001, batch 128, 30 fixed epochs, ordinary cross-entropy.
Select maximum validation accuracy with earliest tie, preserving E013 separately.
Same shuffled fitting-ID sequence and optimizer-step count. Augmented training
pools original features with two per-ID/seed 42 augmented passes (view epochs 1/2)
using E016's moderate crop/flip/jitter settings; each fitting image appears once
per head epoch, sampled uniformly among its three cached views. Validation stays
deterministic/original for head selection. No encoder gradients or extra labeled data.

Ten-view inference: resize shorter edge 320 bicubic, five 288-pixel crops (four
corners+center), each plus its horizontal flip. Normalize as E013, then average
softmax probabilities (not features/logits). Extract validation view features
once for both frozen heads; record this shared cost rather than implying free
inference. Save exact recipes and source/feature hashes for automated inference.
No competition-test inference or Kaggle upload in this suite.

Report accuracy, cross-entropy, paired corrections/regressions and descriptive
bootstrap intervals, not independent test claims. Verify control reproduction,
unchanged encoders, saved-head reloads, GPU/CPU probability parity, and actual
image recipe spot checks. Full new-split confirmation is separate; if a candidate
improves by at least 5 images, predeclare confirmation seed 1337 now and fit fresh
heads using only that split's fitting IDs, with epoch counts locked from this
original comparison. Do not reuse fitted heads or shop confirmation splits.

## Outcome — 2026-12-03

Completed: 944/1066 (88.5553%), cross-entropy
0.385652. Versus E013: corrected 10, regressed 13,
net -3. Selected head epoch 17.
Source b505f5a4d5ea7025b41e9c496c7fc116604c494f, clean at launch. Existing source
module remained unchanged while separate confirmation/V2 code was prepared.
Encoder unchanged. Full-source control exactly reproduced every E013 tensor/label.

Verification: saved heads/cached features reproduce all 1,066 labels. The augmented
single-view model was independently re-evaluated on every validation image; each
ten-view recipe was independently checked on 16 actual validation images. Do not
claim all ten-view images were independently re-encoded twice. Exact probability
tolerances/digests are in the shared verification.json. All 31 current tests pass.

Augmented+ten-view reached 957/1066 (89.77%), versus 947/1066 (88.84%) reference.
Its +10-image gain qualifies for predeclared fresh-head seed 1337 confirmation;
original descriptive paired 95% interval spans zero. Keep it provisional, with
no new public Kaggle accuracy claim. Fixed single-view augmentation alone 944,
original-head ten-view 948. No settings/weights/epochs were added after results.
No test predictions or Kaggle upload occurred in this suite. Full probability
caches/checkpoints stay under ignored outputs/E017-E019-views-v1/.
