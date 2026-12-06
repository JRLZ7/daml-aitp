# E016 — augmented ConvNeXt adaptation GPU handoff

Date: 2026-12-02. Decision D-E016. Status: planned; full experiments not yet run.
Jason requested further accuracy work and asked Codex to prepare/push runnable
code for a teammate's possible NVIDIA laptop. Codex implements and locally checks
the workflow; no GPU training contribution is assigned until someone executes it.

## Fixed comparison

Start both conditions independently from the same pinned E013 ConvNeXt-Base
checkpoint (SHA256 in configs/convnext_augmented_finetune.yaml). It used ImageNet-22k ->
ImageNet-1k author weights, then a fitted 67-class head. No external scene data.
Use the committed 4,261 fitting/1,066 validation split and classes.csv order.
Parent reference: 947/1066 (88.84%) local validation. Jason reports Kaggle public
score 0.88805 for S002; this is a distinct evaluation and its submission ID is not
known. Opponent 92% is a user-reported public score, not our own measurement.

Five epochs, batch 8 with accumulation 4 (effective 32), seed42, AdamW, head LR 1e-4,
backbone LR 2e-5, matrix weight decay 0.01 (bias/norm no decay), smoothing 0.1,
gradient norm clip 1.0, cosine LR decay to 10% of initial LR over five epochs.
CUDA uses fp16 autocast/GradScaler with overflow skips logged. Validation is fp32.
MPS/CPU use fp32. Hardware may produce different rounded probabilities.

Both conditions use 288-pixel bicubic random-resized crops, scale 0.7–1.0,
ratio 0.8–1.25, horizontal flips 0.5 and mild color jitter specified in the YAML.
Per-image/epoch CPU seeds and deterministic image order make input digests match
across sequential conditions, independently of model RNG. Validation retains
E013's original published 288-pixel policy. Encoder modules remain in evaluation
mode to suppress stochastic layers, but selected parameters receive gradients.

Control adapts only the scene head. Treatment adapts the entire ConvNeXt encoder
plus scene head. A lighter `--scope last-stage` option adapts only encoder stage 3,
its final head normalization and scene head; use a fresh suite ID/note for that
separate comparison. This supersedes the initially discussed shared-prefix Mac
implementation: full-network GPU adaptation cannot share a frozen prefix with
its control. The two conditions are run independently for this GPU handoff.

Select each condition's best trained epoch 1–5 by validation accuracy, earliest tie.
Do not extend epochs or search settings after results. Keep original E013 if no
candidate improves. No claim that reaching 92% is guaranteed. Parent validation
predictions are measured on the actual execution hardware before adaptation.
Frozen parameters/buffers must remain unchanged, and trainable tensors must
update. After training run scripts/verify_adaptation.py to independently reload both
best.pt files and compare every validation label/probability with saved results.

## Handoff and reporting

See docs/GPU_HANDOFF.md for Windows/Linux setup, exact launch commands, missing
parent-weight handling, smoke testing, checks, outputs and contribution records.
A regenerated parent is a new source run: use all three explicit parent overrides
and document it; never silently substitute under E013's checksum/score.

A smoke test uses only 16 fitting and 16 validation images and one epoch. It is a
code diagnostic, not a valid accuracy experiment, and creates no results.csv row.
Record actual smoke evidence separately; no CUDA verification is claimed from
Mac/CPU tests. Full trained assets remain ignored. No test inference, manual
labeling, test fitting, leaderboard upload or fresh-split confirmation is part
of E016. Return both conditions' results, including regressions and failures.

## Local execution evidence — 2026-12-02

Full five-epoch training remains **unexecuted**. Codex ran a real-image MPS
smoke suite from clean committed source 44dea27: one epoch, 16 fitting and 16
validation rows, microbatch 2/accumulation 2. Both conditions completed forward,
backward, optimizer, validation, checkpoint saving and independent reload.
Head-only trained 68,675 parameters and preserved all 342 encoder state tensors;
full adaptation trained 87,635,139 parameters and changed encoder/head weights.
Image/order digests match between conditions. Reload reproduced every diagnostic
label, maximum probability differences 2.82e-8 (control) and 2.67e-8 (full).
All 24 repository tests pass, including per-image augmentation seeding, scope
isolation and partial-tail accumulation. Dependency/diff checks pass.

This is functional evidence on Mac, **not CUDA/AMP execution or an accuracy gain**.
No smoke score entered experiments/results.csv; 11 historical rows remain intact
on this branch. Compact evidence: experiments/metrics/E016-local-smoke-v1/.
Large/ensemble experiments remain on their independent PR and were not merged
into this branch. GPU execution/results are handed off via docs/GPU_HANDOFF.md.
