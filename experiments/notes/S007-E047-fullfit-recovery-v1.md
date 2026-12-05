# S007 final-fit submission recovery

Pre-run, D-F001. Spencer requested continue/status on the authorized CSV task. S006 process vanished; reserve fresh ID, preserve failed run. Same completed F001 five classifiers, equal voting, CPU4/batch4. Reuse only completed S006 test feature files with exact checkpoint/class/ID checks, fresh eight-image feature checks, and input hashes. Recompute probabilities and verify saved classifier parity. Remaining three encoders run on all test images. New submissions/final/E047_fullfit_S007.csv; preserve S005. No training or upload; no independent validation/test score. Codex executes.

Completed: all5 members on1340 test images; saved probabilities exactly reproduce equal-vote CSV and sample ordering. All checkpoint/source/data/test-image hashes and source-code snapshot unchanged. Two recovered feature files passed8 sampled actual-image checks each; remaining three extracted anew. CSV submissions\final\E047_fullfit_S007.csv, SHA256 409382ea976c535c9425a8c3ff62d032ea76e111dbdd39d7bbf106e9644ea6b0. S005 unchanged, 22 predicted labels differ. No independent validation or test accuracy and no upload. Temporary idle-sleep request released. Codex executed recovery, QC and provenance.

## Reported test result

Spencer reported **91.293% test accuracy** on December 4, 2026. S005's reported
score was 90.796%, a difference of 0.497 percentage points. S007 is 0.707
percentage points below 92%. The platform and evaluated subset were not independently
confirmed. See the [reported result](../metrics/S007-E047-fullfit-recovery-v1/reported_test_result.json).
