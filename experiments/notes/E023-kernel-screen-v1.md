# E023/E024 — nonlinear frozen features and encoder fusion

Date: 2026-12-03. Predeclared before scores, under Jason's instruction to pursue a larger gain.
Owner/execution: Codex under Jason direction; team must understand AI-assisted code.
Continue the existing unmerged accuracy branch/PR7 because this builds on its V2
and confirmation implementation. Main remains unchanged; no teammate work merged.

Hypothesis: the current linear head limits use of ImageNet representations.
Test exactly four RBF SVMs: V2 alone and equal V2+original-ConvNeXt feature fusion,
each C=10 and C=100. Gamma fixed 1.0. L2-normalize each image's encoder vector,
concatenate and divide by sqrt(number of encoders). This uses no estimated
validation/test statistics. No gamma grid, new encoders, calibration or external data.
SVC probability=False, break_ties=True, tol=.001, max_iter=-1, cache1024MB, seed42.
Retain all negative outcomes and convergence status. Classification labels only;
SVM margins are not calibrated probabilities, so no invented log-loss/confidence.

Original 4261/1066 fitting/validation IDs and classes.csv order. Validate source
feature IDs/labels/split and frozen source checkpoint hashes. No test data used.
Compare to E021: 964/1066. Choose highest original correct count; ties fewer
encoders then lower C. Eligibility for confirmation: at least969 (+5 correct).
Conditional E024: fit winning settings afresh on existing seed1337 assignment,
compare directly with its fresh V2 reference944/1066. No parameter search or new
split. Confirmation reuse and repeated model selection remain limitations.
Only treat it as a new candidate if it beats944; no promise of statistical or
independent-test improvement. No automatic test inference/upload in this suite.

Retain joblib model, source/config/feature hashes, actual environment/commit,
per-image labels, per-class metrics, paired changes and saved-estimator exact
prediction reproduction. Cache-based parity alone is not full-image verification;
if adopted, independently re-encode validation images through saved encoders.
Implementation references: https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html
and https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.normalize.html

## Outcome

All four converged and saved-estimator predictions reproduce every validation
label. V2 C10:958 (89.87%); V2 C100:956 (89.68%); fusion C10/C100:955
each (89.59%). None beats original V2 linear964 (90.43%), so E024 confirmation
was ineligible/skipped; no new model adopted or test inference. Source c90039e,
clean at launch. CPU fitting/prediction ranged18–26seconds per candidate.
Observed sklearn1.9 probability-parameter deprecation warning has no score effect;
probability=False throughout. Codex implemented/executed under Jason direction.
Keep S003, stop this finite grid, and test actual encoder adaptation separately.
