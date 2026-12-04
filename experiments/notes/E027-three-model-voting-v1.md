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

## Completed outcome

Both equal probability averaging and majority voting scored 956/1066 (89.6811%), versus members 946, 946 and 924. This is five additional correct examples (+0.4690 percentage points) over E020/E015's previous 951. Hard voting had 28 ties resolved by the predeclared rule. Hard and soft methods have the same accuracy, not necessarily identical predictions. Full-image reload of all three members and both ensembles passed; maximum member probability differences 4.4409e-16, 5.88374e-7 and 2.08371e-6. Fixed membership and rules were declared before E026 results; no weight search or test data. Validation was repeatedly inspected, so this is not independent test confirmation and is short of the five-point goal. Codex implemented, executed and verified. Full hashes and paired comparisons retained locally.
