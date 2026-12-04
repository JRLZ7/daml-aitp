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

2026-12-04 explicitly approved again by Spencer (Approved by me) after automatic approval review blocked the planned deeper run. D-R004 after verified E047 equal968/1066 remains below981. Same original source/cache-boundary/training recipe. Reference changed before execution from obsolete E028 to pinned E047 equal (manifest ac0ff0652a131c7350c6aed40ced223219f937cebd391009e0278dad0fbc665a); fixed50/50 TTA blend. No deeper gain measured. E036 must wait for source/config-hashed restart/deployment preflight. No E023/BEiT restart. Codex executes at Spencer request.
