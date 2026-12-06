# E032-augmented-final-stage-v1

Pre-run note, 2026-12-03. D-E031. Codex at Spencer's explicit >=92% request.
Start from independent E015 epoch5 (951/1066), use verified E031 fitting caches:
center plus four deterministic augmented views. Per image/epoch use one view,
cycling with stable per-image seeded offsets; keep 4261 samples per epoch.
Only final ConvNeXt stage and scene head train. AdamW LR1e-5/1e-4, decay .05,
label_smoothing .1, cosine decay to .1 of starting LR, batch16, CPU4, float32,
20 epochs. Evaluate original center validation each epoch; include epoch0 and
select highest accuracy with earliest-tie rule. Preserve initial and old best.
After selection evaluate fixed two-view center/flip mean and fixed 50/50 average
of that TTA with the immutable E028 weighted ensemble. No weight/threshold search.
Verify unchanged prefix and full-image reload for selected center/TTA/combined
outputs; save every epoch and actual metrics. No test fitting or label recovery.
Main validation is repeatedly inspected, not independent test confirmation.
92% means >=981/1066 correct; it is a target, no gain assumed. Leave E023 paused.

Pre-execution clarification: 20 is the maximum epoch count. Stop early only if center validation reaches the explicit >=981/1066 target, then finish all full-image checks. Fixed blend uses the selected checkpoint's center/flip TTA at 50% and E028 at 50%; no search. This is declared before training starts.


2026-12-04, before fitting: add EMA decay .999 on trainable parameters only. Select raw/EMA center accuracy with earliest-epoch then raw tie rule, maximum20 epochs/target stop unchanged. Frozen-prefix tensors are never averaged. Old waiting launcher intentionally replaced before cache completion to guard this updated config; no E032 training had started. Cache data/policy unchanged. No gain assumed.

Completed all20epochs in119.70minutes including verification. Selected epoch0,
the initial E015 checkpoint: center951/1066 (89.2120%), TTA950 (89.1182%),
fixed E028 blend959 (89.9625%). No trained update beat the initial center score;
there is no measured augmentation/EMA training gain. The blend's one-example
gain versus E028 is inference-only (24 corrections/23 regressions), and remains
below the newer E037966. All raw tensors equal the initial selected state;
fresh-image labels match all three variants. Center/TTA probabilities match
exactly; blend maximum difference3.252e-7. Saved checkpointSHA256
1e69d4d16025f1cb793698b2df869c30d3c423be4c7cdda10cd6b45403d93080.
Full history/config/source/environment/verification preserved; compact reports
in experiments/metrics/E032-augmented-final-stage-v1. Codex implemented, ran and
verified at Spencer's request. E034 mixup from the independent frozen control
has started after all checks passed; E023 remains paused. Target981notreached.
