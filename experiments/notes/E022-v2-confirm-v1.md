# E022 — locked-epoch V2 confirmation

Date: 2026-12-03. Decision D-E022. Status: predeclared before E021 execution.
Conditional eligibility: E021 must add at least 5 correct images over E013's 947
on the original shared validation split. Otherwise record a skipped confirmation.
No model, epoch count, resolution or view changes after E021 results.

Use E020's already predeclared seed 1337 assignment, with the same fresh 9-epoch
original ConvNeXt baseline predictions. Reuse that baseline fairly; do not fit
it on different IDs or pick a new split. This is another selected-method check on
that assignment, not a new independent test. Multiple comparisons remain a caveat.

Train a fresh V2 head from seed 42 using only the NEW fitting IDs and frozen
ImageNet encoder features. Lock epochs to the E021 selected original-split count;
do not pick an epoch on confirmation validation. Use native 384 squash input
features and the same head optimizer/recipe. Compare on exactly E020 validation
IDs and label order; save complete predictions, weights, source/cache hashes and
paired results. No encoder adaptation, validation fitting, test inference or upload.
Codex executes under Jason's ongoing accuracy-work request; no GPU teammate credit.

## Outcome — 2026-12-03

Completed with a freshly initialized head and fixed 27 epochs: 944/1,066
(88.5553%), versus the fresh E013 baseline's 939/1,066 (88.0863%). Corrected
41 and regressed 36, net +5 (+0.4690 percentage points). The descriptive paired
95% interval [-1.1257, +2.0638] percentage points spans zero. This confirms only
a modest directional improvement; reused confirmation data and multiple method
comparisons limit inference. The view candidate scored 945 on this assignment;
the predeclared selection rule uses the highest original-fold score among
directionally improving candidates, so V2 (964 original correct) is selected.

Saved weights independently reproduced all 1,066 actual-image labels; cache
predictions, frozen encoder, class mapping and split membership also matched.
Source 96f46dfc7c6a2755dd97d50290417c543f9e7ffb, clean at launch.
Codex executed and documented the comparison under Jason's direction. No test
inference or upload occurred in E022. Next: fresh 27-epoch all-data head refit,
with the encoder frozen and no new validation score attributed to that model.
