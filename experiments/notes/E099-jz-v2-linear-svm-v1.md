# E099 JZ — final V2 linear-SVM check

2026-12-05, predeclared at Jason request for final pushes. Codex executes.
Use verified E021 frozen V2 384 squash features and checkpoint, exact original
4261/1066 shared split. No new source or test data. Three fitting-only CV
candidates: C=.1,1,10, no additional scaling beyond per-image L2, no class
weights. Same seed42 three stratified fitting folds for selection and sigmoid
calibration with ensemble=False. Select CV accuracy then smaller C before looking
at main validation. Reuse src.svm_search, independently verified saved bundle.
Compare once to E021964/1066. Gate +3 images for further attention; negatives
retained. No automatic promotion, test labels, Kaggle upload or claim of an
independent test estimate. This can run while S010 probability transfer is pending.

## Outcome

Completed: fitting-only CV chose C1 (3811/4261,89.4391%). Main validation957/1066
(89.7749%) versus original linear964/1066. Corrected17, regressed24; do not adopt.
All candidates and selected calibration converged; saved-estimator probabilities
reproduce exactly. Source991c4a9, clean at launch. No new encoder passes or test
inference. Codex executed; team member credit not inferred. Bundle remains local.
