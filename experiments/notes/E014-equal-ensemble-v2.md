# E014-equal-ensemble-v2

Date: 2026-12-03. Decision: D-E014. Status: predeclared retry.
Same fixed equal-weight comparison and ownership as E014-equal-ensemble-v1.
Only prerequisite change: canonical LF split ID bytes restored after the Windows
checkout conversion. Expect compact CSV rejection because full distributions are
absent; do not fabricate an accuracy. Record actual failure and preserve v1.

## Outcome

Failed as expected with a clear full-probabilities-required error after shared
manifest/split validation passed. No ensemble score, fitting, test inference or
upload. Failure recorded in results.csv; traceback/config in local outputs.
