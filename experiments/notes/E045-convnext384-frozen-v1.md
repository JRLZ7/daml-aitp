# E045-convnext384-frozen-v1

Pre-run,2026-12-04. Codex implements/executes at Spencer request. Higher-resolution official initialization of the existing ConvNeXt-Base; same88.6M architecture, ImageNet22k->1k checkpoint pinned/audited by D-E041. Published384 squash preprocessing. Shared split, fitting head30epochs, seeded AdamW. CPU2 batch4. Config configs/convnext384_frozen.yaml. No gain measured; main score must pass actual-image reload. Original outstanding architecture screen stays stopped.

2026-12-04 final status: Cancelled unstarted at Spencer explicit best-CSV-and-stop instruction2026-12-04. Metadata/source-policy tests completed, but no real training or weights download/extraction run; no score. Do not auto-resume.

2026-12-04 reauthorized by Spencer: Follow the document and continue. D-R001. Resume this previously unexecuted reserved ID; preserve cancellation history. E045 now uses CPU4,batch4 and both image checks CPU4; E046 six fitting-CV settings and E047 rules are unchanged. No new gain measured. Keep E023/BEiT stopped, no test fitting or upload.

Completed/verified December4:950/1066=89.1182%, best head epoch23/30. Fitting
accuracy99.9765%; feature extraction4027.94seconds and head fitting1.39seconds.
Frozen encoder hashes match before/after. Reloaded actual-image predictions
match all1066 labels; maximum probability difference1.36e-6. Checkpoint SHA256
d4154b2a2f592231e18076589ad47611c0cfa6298dd53576e7bbd428bd33c2d4.
This is3 more correct than the older frozen head947, but below E037966 and not
a new best. Gains cannot be attributed separately to resolution, initialization
or squash preprocessing. E046 compares the features using matched fitting CV.
Codex prepared the run, trained and verified it; Spencer authorized the plan.
