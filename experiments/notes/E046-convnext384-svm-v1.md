# E046-convnext384-svm-v1

Completed/verified December4:955/1066=89.5872%. Fitting-only CV selected
C1,standardize_l2,no class weighting (3796/4261=89.0871%). All six candidates
converged. Exact matched-fold/feature-hash comparison to E024's six matching
settings:old best3776/4261=88.6177%, new best+20 correct. These are CV selection
diagnostics, not an independent nested-CV estimate. All1066 actual-image reload
labels and probabilities match exactly (maximum difference0). Bundle SHA256
112497d2a50e419a366d03ed2fd12017f5bf08b691324eafe20902eafe776a99.
This improves the earlier frozen single-SVM951 by4, but remains below E037966.
The positive matched fitting evidence justifies the already planned E047 test;
no test feedback or validation-weight search is used. Codex executed and verified
the run at Spencer's request; compact comparison and proof archived.

Pre-run,2026-12-04. Codex implements/executes at Spencer request. Use E045 pooled features and unchanged frozen encoder. Six fitting-only3fold CV settings (C .1,1,10 x none/standardize_l2; no class weighting). Config configs/convnext384_svm.yaml. No validation fitting. Compare to E037966; actual-image verification required. D-E041.

2026-12-04 final status: Cancelled unstarted at Spencer explicit best-CSV-and-stop instruction2026-12-04. No score or measured gain. Do not auto-resume.

2026-12-04 reauthorized by Spencer: Follow the document and continue. D-R001. Resume this previously unexecuted reserved ID; preserve cancellation history. E045 now uses CPU4,batch4 and both image checks CPU4; E046 six fitting-CV settings and E047 rules are unchanged. No new gain measured. Keep E023/BEiT stopped, no test fitting or upload.
