# E031-augmented-prefix-cache-v1

Pre-run note, 2026-12-03. D-E031. Codex at Spencer's request to improve current
models toward >=92% and leave outstanding backbones paused. Cache four fitting
augmentations using the unchanged E015 prefix at 288px: RandomResizedCrop scale
.7-1, ratio .8-1.25, bicubic/antialias; horizontal flip .5; ColorJitter brightness,
contrast,saturation .1, hue .03; original ImageNet normalization. Seed each ID/view
using SHA256(seed42,view,id) in forked Torch RNG. Keep original center fitting and
validation activations. Cache deterministic validation flip for inference only.
Verify classes, committed split/labels, source/input policy, exact prefix digest,
original cache sampled batches, new-cache sampled batches and all file hashes.
No fitting, test data or new accuracy claim. Partial outputs remain local; only
complete verified caches feed E032. About 12GB additional cache. Do not resume E023.

## Completed outcome - 2026-12-04

Four augmented fitting views and the original center view are ready for 4261 fitting images; center/flip validation views cover1066. All row/label mappings, sampled source-image comparisons, prefix-state digest and file hashes passed. Manifest SHA256 24b2c70d454610393f9cb62f7126ae718e7f7f3efd41a3becfed6e6d6c87d891. No new accuracy from cache construction. Corrected only the derived progress.json complete flag after completion; the verified input manifest and activation files are unchanged. Codex constructed/verified. E032 automatically started using the declared guarded config; E023 remains paused.
