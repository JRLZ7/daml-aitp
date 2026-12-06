# E042-calibrated-context-v1

2026-12-04 restart recovery: use configs/calibrated_context_recovery.yaml,
whose sole change is the context artifact directory E043-context-recovery-v1.
The original E040 low crop is hash-verified; its incomplete high crop is recomputed.
All calibration parameters and combination rules remain unchanged (D-E040).

Pre-run,2026-12-04, before E041 fitting/E040 validation outcomes. D-E039. Codex at
Spencer's request. Conditional on source trials finishing below981correct, apply
both fixed E041 calibration variants to each E040 raw-member center/low/high view,
combine category weights within view, then mean three view distributions equally.
No refitting, parameter/view search or new image passes. Require exact base manifest,
CP order, classes/split/IDs and all source/file hashes. Export both exact inference
manifests and actual paired main-validation results. Fitting data remain E041 OOF
only; test labels never used. No gain assumed; repeated validation is not an
independent test. Keep E023 paused and stronger completed artifacts intact.

2026-12-04 final status: Failed before producing variant scores: recovery configuration changed context_directory to E043 but reference_predictions still pointed at incomplete E040/weighted/val_predictions.csv. This was a Codex configuration oversight. Failure preserved, not retried because Spencer explicitly requested best CSV and stop.
