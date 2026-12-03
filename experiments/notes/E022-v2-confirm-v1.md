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
