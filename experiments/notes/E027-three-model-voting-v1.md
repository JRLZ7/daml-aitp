# E027-three-model-voting-v1

Pre-run reservation, 2026-12-03, D-E027. Codex at Spencer's explicit request.
Fixed members before E026 results: its tuned-feature SVM, E022 EfficientNetV2-M,
and E017 independent DeiT-384. Evaluate both equal-probability mean and majority
vote with probability tie break among tied classes, final ties by class order.
No partner/weight search, no multiple ConvNeXt heads, no test fitting/inference.
Same committed split/classes. Preserve all member model and prediction hashes.
Hard vote fractions are not calibrated probabilities. Report both outcomes,
paired errors and full-image parity; preserve existing best models. Resume E023
after this phase. No assumed improvement or independent test claim.
