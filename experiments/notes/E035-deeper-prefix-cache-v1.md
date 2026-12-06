# E035-deeper-prefix-cache-v1

Pre-run, 2026-12-04. D-E034. Conditional on E032/E034 finishing below981/1066;
keep E023 paused. Codex at Spencer's current-model >=92% request. Recompute center
and four fitting augmentations plus center/flip validation before the last6
stage2 blocks of our existing ConvNeXt. Independent frozen control checkpoint
SHA256464f140c02a9294f10d54492b53b0ee13157d605a020b942293a00e4c38f7b61.
No test data or new pretrained sources. Preserve committed IDs, labels/class order,
source/preprocessing metadata, deterministic ID/view seeds and all file hashes.
Check prefix+suffix composition against full-image model before caching; sample
first/last image batches independently after each write. Cache only; no accuracy
claim. Config configs/deeper_mixup.yaml, batch8, CPU4. Preserve old caches.

2026-12-04 final status: Cancelled unstarted at Spencer explicit best-CSV-and-stop instruction2026-12-04. No outcome or measured gain; do not auto-resume.

2026-12-04 explicitly approved again by Spencer (Approved by me) after automatic approval review blocked the planned deeper run. D-R004 after verified E047 equal968/1066 remains below981. Same original source/cache-boundary/training recipe. Reference changed before execution from obsolete E028 to pinned E047 equal (manifest ac0ff0652a131c7350c6aed40ced223219f937cebd391009e0278dad0fbc665a); fixed50/50 TTA blend. No deeper gain measured. E036 must wait for source/config-hashed restart/deployment preflight. No E023/BEiT restart. Codex executes at Spencer request.

Completed 2026-12-04: 89.792881 minutes, all seven cache views created (five fitting, two validation), 4261 fitting and1066 validation IDs/targets match. Frozen prefix unchanged; sampled source-image and boundary-composition checks pass. Manifest SHA256 f0d52e40cb9751de5535e8de27088cf915efb1066ea2c8c81145c5e7aceb3c32. This is cache construction, no trained accuracy claim. Compact provenance archived under experiments/metrics/E035-deeper-prefix-cache-v1; large activation arrays remain ignored local outputs. Codex executed and checked at Spencer request. E036 automatically started after the approved readiness checks.
