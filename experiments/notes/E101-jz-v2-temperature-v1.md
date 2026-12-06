# E101 — fitting-only V2 temperature and one fixed blend

2026-12-05. Jason explicitly requested calibration then fine-tuning, on main.
Codex implements/executes. Freeze exact E021 source and feature cache/split.
Use three stratified seed42 folds of4261 fitting images. Fresh head seed42 each,
AdamW original settings,27 epochs locked from E021,1024->67. Generate exactly
one held-out logit vector per fitting image; no validation labels enter fitting.
Optimize one log-temperature over[log(.25),log4] by bounded scalar OOF NLL,
xatol1e-5. Persist temperature before reading/scoring main validation predictions.
Same source head argmax remains964 correct. Test exactly80% S010 +20% calibrated
V2. Require985/1066 (+3) to consider export. No new weight/temperature grid or
per-class rules. Repeated selected-data validation is not an independent test.
Retain all outcomes, folds, logits, head weights, source hashes and temperature.
Any final-data calibration/refit/export is separate and needs the same procedure
on5327 provided labels, no test labels, exact recipe/checksums and originalS010
archive validation. No automatic Kaggle upload.

## Outcome

Completed. Temperature1.159324874966009, fitting OOF NLL .3740245->.3658390.
Fixed calibrated blend974/1066, identical correct count to raw20% blend and
below S010982: corrected5, regressed13. Gate failed; no export or new T/weight
search. Sourcee31f482, clean at launch. All4261 OOF IDs covered once, fitting
folds exclude main validation, saved1066 blend labels independently reproduce.
V2 argmax unchanged. No test inference or upload. Codex executed under Jason
direction. Proceed only to separately declared E102 representation adaptation.
