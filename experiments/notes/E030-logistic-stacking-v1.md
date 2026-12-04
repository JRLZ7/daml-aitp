# E030-logistic-stacking-v1

Pre-run note, 2026-12-03, D-E030. Codex at Spencer's request for improvement.
One fixed StandardScaler + LogisticRegression(C=.1, lbfgs, max_iter2000,
tol1e-4, seed42), L2/multinomial, on E028's fitting-only OOF outputs; same dropped
last-class features as E029. No search or validation fitting. Compare 958/1066
category weighting, 952 equal mean, LDA951/QDA938. Preserve all methods.
Reject nonconvergence; export and joblib-roundtrip then check against E028's
verified fresh full-image member outputs. Reuse its exact member checkpoints,
class/ID order and hashes; no additional encoder pass or test fitting/inference.
Main validation has been repeatedly inspected, so no independent test claim.
No gain assumed. Resume remaining E023 models after this ensemble phase.

## Completed outcome

The single fixed logistic stacker converged without warnings and scored952/1066 (89.3058%), equal to its matched unweighted baseline, below weighted958. It corrected21/regressed21 against equal averaging. Bundle round-trip and fresh full-image-output checks passed, all labels match. No further C search. Codex implemented, fitted and verified; no test data. Subsequent priority: augmentation/regularized current-model training toward92; E023 must stay paused.
