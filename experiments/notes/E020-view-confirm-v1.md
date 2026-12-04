# E020 — predeclared fresh-head confirmation

Date: 2026-12-03. Decision D-E020. Status: planned, conditional on E017–E019.
Codex executes under Jason's continuing accuracy-work authorization.

Before observing any treatment scores, fixed the eligibility threshold at least
+5 correct original-validation images over E013. Choose the eligible candidate
with maximum correct count, tie-breaking fewer inference views then unaugmented
head. If none qualifies, record a skip with no confirmation accuracy rows.

Stratified validation fraction 0.2, seed 1337, neutral IDs sorted before splitting;
sort both resulting ID subsets. Store assignments/metadata under outputs/ only,
leaving committed baseline splits unchanged. This is confirmation after repeated
selection on the same provided labeled data, not an untouched independent test.

Use the exact frozen ImageNet encoder and cached feature rows, aligned by IDs
and original class order; no model adapted to old fitting data is reused. Every
classifier starts fresh from seed 42. Any head using augmented features receives
original+two seeded view features of only its NEW fitting IDs. Additional pure
feature extraction for missing new-fitting/new-validation rows is allowed;
no new-validation feature/label enters parameter fitting or learned scaling.

Original baseline head: fixed 9 epochs, the original E013 selected count.
Candidate head: fixed selected count from E017 if augmented, otherwise 9.
No epoch selection on the confirmation split, no LR/weight/view/seed grid, no
confirmation-split shopping. AdamW and other head settings remain as E017.
Evaluate the selected method's exact inference policy against the new baseline.
Record both point estimates, paired corrections/regressions and descriptive
uncertainty, plus source/cache/checkpoint hashes and input ID assignments.
No Kaggle inference or upload here. Report regressions and failures honestly.

## Outcome — 2026-12-03

Fresh baseline 939/1066 (88.0863%), candidate 945/1066 (88.6492%): corrected 24,
regressed 18, net +6 (+0.5629 percentage points). Fixed epochs 9 and 17; no epoch
selection on the confirmation split. Original-split gain was +10 images.
Direction repeated, but descriptive paired 95% interval [-0.5629,+1.7824] percentage
points still spans zero; this is modest supporting evidence, not proof of a
large or independent-test gain. Validation sets/source data overlap prior work.

Fresh head fitting used only the new 4,261 fitting IDs. The ImageNet encoder was
unchanged. All 1,066 saved-head predictions reproduce from weights/cache; 16 actual
images per method independently checked, all labels matched. Shared feature
completion needed 875 formerly-held-out fitting rows and 875 new view-validation
rows. Per-head registry timing excludes that shared feature completion.
Source 2d855477ecb741b045ba0af618c9f7290b0d3b6a, clean at launch.
Compact assignments, metrics, lineage, recipes and verification are retained.
No test inference or upload. Preserve as a candidate while the separately
predeclared V2 experiment runs; any final all-data refit is a separate step.
