# E024-linear-svm-search-v1

Pre-run note, 2026-12-03. D-E024. Owner Codex, at Spencer's request.
Reference E020 calibrated linear SVM: 951/1066, C=1, fitting-only 3-fold sigmoid.
Pause E023 after ResNeXt verification, then run 28 fixed SVM settings on cached
E015 frozen ConvNeXt fitting features. Same committed split/classes, seed 42.
C 0.03/0.1/0.3/1/3/10/30; class weights None/balanced; extra scaling none or
fit-only StandardScaler followed by L2. Three fitting-only stratified folds;
select pooled fitting-CV accuracy, ties smaller C, no extra scaling, no weights.
Exclude candidates with convergence warnings. max_iter=20000, tol=1e-4.
Calibrate only the selected pipeline on fitting folds and evaluate shared main
validation once; do not select settings by main-validation results. No test data.
Export standalone bundle compatible with src.classifier_screen evaluate/predict,
verify joblib round-trip and full-image parity before resuming E023. Codex owns
implementation/execution/verification. No presumed improvement or course score.

## Completed outcome

All 28 candidates converged. Fitting-only CV selected C=0.3, StandardScaler then L2, no class weights (3784/4261, 88.8054% fitting CV). Main validation: 950/1066 (89.1182%), versus E020 951; corrected 7 and regressed 8, with 21 prediction disagreements. Joblib probabilities round-trip exactly. Full-image reload matches every label, maximum probability difference 1.1103e-16. This search did not improve the existing model; preserve E020. Codex implemented, executed and verified. No test inference. Artifacts local under outputs/E024-linear-svm-search-v1.

