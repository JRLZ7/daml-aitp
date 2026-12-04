# E028-category-voting-v1

Pre-run reservation, 2026-12-03. D-E028. Owner Codex at Spencer's request.
Learn class-specific weights from three-fold fitting-only OOF predictions of
frozen ConvNeXt SVM (E020 C=1), EfficientNetV2-M and DeiT-384. Original sources,
shared split/classes, seed 42; original SVM nested calibration; neural heads fixed
at 18 epochs with original recipe, no outer-heldout checkpoint selection.
Use q=(2TP+32*global_accuracy)/(2TP+FP+FN+32), class weights normalized q^4.
Save weights before main-validation reporting, no parameter search. Compare exact
same members' equal mean and category-weighted scores. Per-category validation
reports for completed local models are descriptive only. Frozen encoders avoid
fine-tuned-encoder inner-fold label exposure. Existing epoch/model choices reused
main validation, so final scores are not independent confirmation. No test data.
Save source/model/weight hashes, OOF IDs and predictions, per-class quality,
precision/recall/F1/confusions, both outcomes and full-image parity. Preserve
E027 (different ConvNeXt member); keep models intact, then resume E023.

## Completed outcome

Fitting-only OOF weights were saved before validation reporting. Matched equal mean: 952/1066 (89.3058%); category weighting: 958/1066 (89.8687%), six corrections and zero regressions. E027 used a different ConvNeXt member and scored956; the two-example best-score increase is not the matched six-example weighting effect. Full-image reload preserved every member and both ensemble labels; fresh member probabilities and SHA-bound verification are retained for stack checks. Per-category validation precision/recall/F1 and confusions cover 19 completed models/ensembles; fitting-only category evidence has 201 model/category rows. These are not independent test estimates. Codex implemented, fitted, analyzed and verified; no test data.
