# E036-deeper-mixup-v1

Pre-run, 2026-12-04. D-E034. Execute only if E032/E034 miss981/1066 after verification
and E035 completes checks. Codex at Spencer's request, same independent frozen
ConvNeXt source, train only last6 stage2 blocks + stage3 + scene head. Reuse E035
five fitting views, one/image/epoch. No validation/test fitting or new backbones.
CPU4,batch8,20max epochs, AdamW stage2/stage3/head LR5e-6/1e-5/1e-4, decay.05,
cosine final factor.1, manifold mixup Beta(.4,.4), no label smoothing, EMA.999.
Retain epoch0 and select raw/EMA center accuracy, earliest ties. Stop at981correct.
Then fixed center/flip mean and50/50 E028 blend; require fresh full-image parity
and exact unchanged state outside trainable parameter names. Main validation is
repeatedly inspected;92% is a target, no unmeasured gain claimed. Deeper recipe
trades CPU time/new cache storage for greater representation adaptation.

2026-12-04 final status: Cancelled unstarted at Spencer explicit best-CSV-and-stop instruction2026-12-04. No outcome or measured gain; do not auto-resume.
