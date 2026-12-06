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
