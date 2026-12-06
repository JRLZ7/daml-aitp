# E015-convnext-independent-v1

Date: 2026-12-03. Decision: D-E015. Status: predeclared, not measured.
Execution owner: Codex, authorized by Spencer. No Jason scene checkpoint is used.

Hypothesis: adapting the final stage of an ImageNet ConvNeXt improves upon its
frozen representation. Start from the existing pinned ConvNeXt ImageNet-22k -> 1k
source/revision, never scene-trained external weights. Follow
configs/convnext_finetune.yaml: shared 4261/1066 split, seed42, published 288px
deterministic transforms, no augmentation, no test fitting/inference/upload.

Because the trained E013 head is unavailable, first train a fresh linear head
with the E013 30-epoch AdamW recipe, selecting accuracy/earliest tie. Save this
local frozen control separately, then initialize final-stage adaptation from it.
Fine-tune encoder.stages[3] and the scene head for 10 fixed epochs with AdamW,
encoder lr1e-5, head lr1e-4, decay0.01, batch8. Earlier stages and the encoder's
output normalization stay frozen/eval. Select best fine-tuning epoch by validation
accuracy/earliest tie. Keep the frozen control as fallback if fine-tuning regresses.
All values are proposals until execution; no post-score extension/grid.

CPU optimization: cache float32 activations after stem/stages0-2 for both splits,
with IDs, targets, source/preprocessing/split metadata. Cache only deterministic
frozen operations; recompute the trainable final stage each optimization step.
Test cached/full forward equivalence and gradient/frozen-state behavior. Cache
is local and may occupy roughly 3.5GB. Shuffle fitting examples, not validation.
Record frozen-state digest equality and trainable-stage changes. Save full
standalone checkpoints compatible with src.evaluate/src.predict and reload parity.

Report local frozen and fine-tuned results separately from historical E013;
hardware/package versions differ. Additional-split confirmation remains separate
work; never reuse this fitted head for a split whose validation IDs it trained on.
Do not claim a higher score without measured full-validation evidence.

## Execution update

Started in Spencer's checkout on 2026-12-03 with existing Python 3.13 / PyTorch
2.15.0+cpu / torchvision 0.29.2+cpu / timm 1.0.22. This differs from Jason's
historical Mac environment; actual environment files are retained locally.
The downloaded weights hash and resolved input policy exactly match E013.
Canonical shared split hashes pass after LF checkout repair. No split replacement.

Launch source: f46937c plus dirty task changes, preserved byte-for-byte in
outputs/E015-convnext-independent-v1/source_snapshot/ with SHA256 hashes.
The run uses that in-memory version. Subsequent changes add numeric-string-ID
handling, Windows mmap cleanup, preflight child-run availability and automatic
source snapshots for future invocations; they do not change the active run's
recipe. Actual course IDs are alphanumeric. All 25 tests pass, including a small
real-timm end-to-end train/export/full-image-reload test. An initial synthetic
test exposed the numeric-ID and mmap cleanup issues; both were corrected.

Wall time includes a long tool/runtime interruption during which cache progress
stalled; do not compare its wall-clock minutes directly with E013's MPS speed.

Interim epoch 3 reached 950/1066 = 89.1182%. At the user's request, S003 took a
fixed copy of that checkpoint, verified full-image parity and generated a separate
submission. This does not mark the ten-epoch E015 experiment complete. E015 and
E017 were briefly suspended for S003 test inference and resumed; wall time includes
that deliberate resource-priority pause. S003's immutable bytes remain separate
from later selected checkpoints.

## Completed outcome — 2026-12-03

All ten epochs completed. Selected epoch 5 scored 951/1066 (89.2120%), four
additional correct examples over the independently reproduced frozen control
(947/1066), correcting 14 and regressing 10. This is a 0.3752 percentage-point
increase on the shared validation split, short of the requested five-point goal.
Full-image reload matches all validation labels, with maximum probability
difference 2.9791e-8. A separate src.verify_finetune run confirmed all 311 frozen
tensors unchanged, final-stage and head updates, and saved control-head parity
(maximum difference 2.9735e-8). Evidence is in metrics.json and
checkpoint_verification.json in the local run directory. Codex implemented,
executed and verified this experiment at Spencer's request; no Jason-trained
checkpoint was loaded. S003 remains the separately frozen epoch-3 submission.
