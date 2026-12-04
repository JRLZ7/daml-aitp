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
