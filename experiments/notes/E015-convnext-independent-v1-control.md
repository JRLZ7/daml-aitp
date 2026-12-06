# E015-convnext-independent-v1-control

Date: 2026-12-03. Decision: D-E015. Status: predeclared.
This is the independently trained frozen-head control produced by
E015-convnext-independent-v1 before any encoder adaptation. Same fitting and
validation IDs, source, transforms, seed, 30-epoch head recipe and earliest-tie
selection as E013. No Jason scene checkpoint. Codex executes at Spencer's request.
Shared feature extraction cost is recorded with the parent run; this control's
registry time covers warmup/export only. See the parent note and resolved config.

## Measured outcome — 2026-12-03

Completed all 30 frozen-head epochs. Selected epoch 9, **947/1066 = 88.8368%**.
All 1,066 predicted labels match historical E013 ConvNeXt after ID alignment:
zero corrections, regressions or disagreements. This reproduces the reference
without Jason's trained scene checkpoint; it is not a new accuracy improvement.

Checkpoint SHA256:
`464f140c02a9294f10d54492b53b0ee13157d605a020b942293a00e4c38f7b61`.
Local path: outputs/E015-convnext-independent-v1-control/best.pt. Head warmup
and export took 0.03273 minutes; the substantial shared extraction cost is in
the parent run. Codex implemented/executed the independent reproduction under
Spencer's direction; original E013 code/source attribution remains in Git history.
Fine-tuning continues as the separate parent comparison.
