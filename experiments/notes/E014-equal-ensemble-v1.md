# E014-equal-ensemble-v1

Date: 2026-11-30. Decision: D-E014. Status: predeclared, not yet measured.
Jason authorized these next experiments. Codex implements and executes them on
Jason's Mac; no unobserved member contributions are assigned. Retain AI disclosure
and review/understand submitted code.

Hypothesis: averaging E013 ConvNeXt-Base and DeiT probabilities improves over
ConvNeXt alone (947/1066). Fixed weights 0.5/0.5, no logits averaging,
calibration, weight optimization or member search. Existing E013 selected
checkpoints; no fitting, epoch selection or new training occurs here.

Pin both checkpoint and saved probability CSV checksums in configs/ensemble_equal.yaml.
Validate class order, split metadata, IDs and true labels against the committed
training-only split; align probability columns by class name, not position.
Evaluate cached probabilities first, then reproduce the ensemble on all 1,066
validation images from saved weights and each member's own preprocessing.
Use batches 16/8, seed42, MPS, no augmentation. Save ensemble.json recipe with
member hashes and explicit weights for automated future inference. Actual test
inference requires a separately requested predict command; none is planned here.

Compare accuracy, cross-entropy, per-class results and paired corrected/regressed
examples against each member. Adopt only a measured improvement over ConvNeXt;
small selected differences require confirmation. Keep a negative result. The
registry train_minutes field is evaluation runtime, not fitting time; metadata
explicitly states training_performed=false. No new weights are trained.

Use the existing 4,261 fitting/1,066 validation IDs and classes.csv order. No test
fitting, manual test labeling, Kaggle upload or new-split confirmation. Both
experiments run regardless of the first score; do not expand settings afterward.
