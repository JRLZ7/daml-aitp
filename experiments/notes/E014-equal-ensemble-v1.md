# E014-equal-ensemble-v1

Date: 2026-12-03. Decision: D-E014. Status: planned, not measured.

User authorized implementing the ensemble and independent fine-tuning. Codex
implements/runs this task in Spencer's checkout; no other contribution inferred.
Hypothesis: equal averaging of E013 ConvNeXt and DeiT probabilities improves on
947/1066. DeiT corrects 46 ConvNeXt errors but regresses 69; this motivates the
test without establishing a benefit. No weight search or calibration.

Use the committed shared split and classes.csv order. Require full probabilities
for every validation ID and exact training labels; reject compact CSVs containing
only labels/confidence. Compare accuracy, log loss, corrections and regressions
against first member (ConvNeXt). Save full ensemble probabilities and source hashes.

Local prerequisite: E013 full probability files and trained weights are absent.
Attempt the archived CSV inputs to verify a clear failure; record failure in the
registry without inventing an ensemble score. Missing probabilities cannot be
recovered from max confidence. Independent fine-tuning proceeds separately.

## Outcome

Failed before probability checking: Windows core.autocrlf changed split ID file
line endings to CRLF, failing the committed split hash check. No model or score.
Restore canonical LF bytes with .gitattributes enforcement and retry under v2.
