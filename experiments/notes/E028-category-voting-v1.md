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
