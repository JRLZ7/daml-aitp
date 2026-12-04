# E040-context-crop-ensemble-v1

Pre-run,2026-12-04. D-E038. Codex at Spencer's current-model >=92% request.
Same four E037 checkpoints and immutable category weights. Fitting-only header
audit:59.19% of4261 images nominally lose >=25% area to square crop_pct1 center
crops; median retained75%, mean80.82%, ignoring resize rounding. Extra room
context may help. Keep each published resize/normalization/input size, changing
only CenterCrop location to low/center/high along longer image axis (horizontal
on ties; center shorter axis). No flips/resolution/weight search/new backbones.
For each view compute matched equal and category-weighted ensembles, then mean
the three per-view distributions equally. Reuse only E037's hashed verified
fresh center outputs; compute both new views from reloaded actual images.
CPU2,batch4 after E039 ends; skip if verified target981already achieved. No fitting
or test labels. Save source hashes/view outputs/manifest/metrics, preserve oldbest.
No gain assumed; repeated validation is not independent test confirmation.

2026-12-04 interrupted by Windows restart at04:52:51. No final verification completed. Artifacts preserved; D-E040 reserves new recovery IDs.
