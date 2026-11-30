# S002 ResNet-50 ensemble submission

Jason requested the submission file. Codex prepared and replayed it on
2026-11-30. See decision [D-E003](../../docs/DECISIONS.md#d-e003-confirmation-protocol-2026-11-30)
and the [confirmation run](E003-confirm-s2027.md).

Use the frozen ImageNet-1K ResNet-50 V2 confirmation checkpoints with their
saved center-crop and whole-image preprocessing. Average the two softmax
vectors with equal weights in the official class order, then take the
top class and write the predictions in sample order. The development
center-only fallback scored lower on confirmation, and the follow-up
ConvNeXt comparison did not clear the recorded promotion threshold.

- Center checkpoint SHA-256 `edea9de3cfc330cd04062cce3e49cd0a1e4e36d7770d44fb18184f593f09831e`
- Whole checkpoint SHA-256 `3f46d31f470820da9c5a4e684630e95d69adeee52e511ecfe776ea285668197c`
- CSV SHA-256 `0b410c990fa8b1e3db9122dd499909e3dc746b884fc80a0e3d33425456c24bb5`

Codex checked both checkpoint hashes and replayed the local generator
at `outputs/E007-E008-confirm-s2027/generate_submission.py` with the
original model loader from local commit `19c077a`. The replay produced
identical bytes. The output has exactly `id,label` columns and 1,340
unique IDs in competition sample order. All labels belong to classes.csv.
The validation score belongs to the reference experiment. S002 is an
inference run, so its training and validation fields are blank.

The competition CSV is a team artifact under
`submissions/final/resnet50_E007_ensemble_50_50.csv` in the local checkout.
