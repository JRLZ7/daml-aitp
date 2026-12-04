# E033-hist-gradient-stacking-v1

Pre-run note, 2026-12-04. D-E032. Codex under Spencer's explicit current-model
improvement objective (>=981/1066). During E031 caching use CPU2 for one fixed
nonlinear stacker on E028 fitting-only OOF probabilities. Concatenate all three
67-class vectors (201 features), no scaling. HistGradientBoosting: LR.05,
60 iterations, 7 leaves/depth3, minleaf20, L2=2, bins63, no early stopping,
seed42. No search or main-validation fitting; compare best958 and matched952.
Full-image-output verification reuses E028's protected fresh member probabilities.
No test data or new backbone runs; E023 stays paused. E032 augmentation/EMA
training remains the primary experiment and is unchanged. No gain presumed.

## Completed outcome - 2026-12-04

The one fixed nonlinear stacker scored938/1066 (87.9925%), below weighted958. It corrected25/regressed39 relative to matched equal952. No warnings; joblib probabilities round-trip exactly and full-image member-output verification reproduced all labels. No gain; preserve E028. Codex implemented, fitted and verified using spare CPU while cache generation continued. No parameter search or test data.
