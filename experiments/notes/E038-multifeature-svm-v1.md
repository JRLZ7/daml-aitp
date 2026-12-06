# E038-multifeature-svm-v1

Pre-run,2026-12-04. D-E036. Codex at Spencer's >=92% current-model request.
Joint linear SVM on per-image/per-component unit-L2 frozen ConvNeXt,
EfficientNetV2-M,DeiT384,ViT-AugReg embeddings, in E037 order. Six fitting-only
3fold CV candidates: C[.1,1,10], scalingnone/standardize+L2, no class weighting.
Select convergence then CVaccuracy/smallerC/no scaling, fit calibrated finalmodel
(sigmoid,3fold,ensembleFalse) without main-validation fitting. Preserve explicit
component order/dimensions/sources/hashes and shared IDs/classes. CPU2, defer until
E037 image verification finishes; batch4 fresh-image verification afterward.
Report one selected main-validation score versus E037 weighted and old SVM951.
Existing single-encoder bundles remain supported. No new/resumed backbones,
Jason-trained weights or test data. No measured gain claimed before execution.

Completed: fitting-only CV chose C1,no scaling,no class weighting (3819/4261,
89.6268% CV), all6 candidates converged. Main validation961/1066 (90.1501%),
correcting10/regressing15 versus E037966. This improves the earlier single-model
SVM951 but not the best ensemble. Bundle reload probability difference0; full
image verification matches all labels/IDs/classes, max probability difference
5.320e-7. Source-bound fresh pooled features are saved and SHA256-bound to the
verifier for E039 reuse. Bundle SHA256
3bcfc6f5277545ac4673af85adb74bb292c2c21368780e7cbffe1819691fd003.
Fit/search/export6.37minutes; image verification took additional time. No warnings.
Codex implemented, fit and verified. Preserve E037 as best; E023 stays paused.
