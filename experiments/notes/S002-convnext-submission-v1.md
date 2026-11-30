# S002 — ConvNeXt submission candidate

Date: 2026-11-30. Decision: D-S002. Status: generated and format-verified;
Kaggle upload/score and selection of final submissions are unverified.

Jason chose to submit the E013 ConvNeXt model and requested the files be pushed
to GitHub. Codex executed inference, validated the CSV, and archived its exact
bytes and provenance. No new training or validation measurement occurred.

- Source run: E013-convnext-frozen-v1, selected epoch 9, 947/1,066 local validation
  correct (88.84%). This is not a Kaggle score. The model used 4,261 fitting
  images; no all-labeled-data refit was performed.
- Pretrained source: pinned ImageNet-22k -> ImageNet-1k author checkpoint documented
  in the E013 run; restore complete saved state with its 288-pixel test transforms.
- Checkpoint: `outputs/E013-convnext-frozen-v1/best.pt`, SHA-256
  `ca262189a9e4af966bc24420ad4168b468913e93f1926963cb3d1fa5805eced7`.
- Inference code commit: `c82e3edbbdf90f6277e5e73981523770841b8119`, clean at start.
  Device MPS, batch 16. Only automated model inference on test images; no manual
  test labeling, test fitting, or source-label recovery.
- Generated CSV: `submissions/convnext_E013.csv` (ignored local original).
- Tracked byte-identical archive: `submissions/final/convnext_E013_S002.csv`.
- CSV SHA-256: `f19c1abd1be98ff48727de09859cb2d4cc8d6187f035652b927d70dfe4493f42`.
- Verified 1,340 unique IDs, exactly id/label columns, complete sample ID order,
  no missing values, permitted label strings. Model probabilities were checked
  for finiteness/shape before CSV generation by src.predict.
- Metadata: `experiments/metrics/S002-convnext-submission-v1/submission_metadata.json`.
  Original local provenance remains under `outputs/S002-convnext-submission-v1/`.

Reproduce from the saved weights (use a new output filename):

```bash
python -m src.predict --checkpoint outputs/E013-convnext-frozen-v1/best.pt --output submissions/convnext_S002_reproduced.csv --device mps --batch-size 16
```

Full trained weights remain local and ignored; GitHub alone does not contain
that asset. Supply team/instructor-accessible weights with the recorded checksum
for the final reproducible package. Record the actual Kaggle submission ID,
upload timestamp, and score when available; do not invent them from local results.
The `final/` archive location does not assert that this is one of the team's two
selected final Kaggle submissions. Retain the prior S001 artifact unchanged.
