# E067 Joint kernel classifier on all seven encoders

D-E067. Fit a single kernel head on all seven cached representations as a
complement to E062. Score one rule after fitting-only selection. Spencer
requested continued improvement and Codex implements and executes the run.

The selected seven-block RBF head gained 14 fitting hits across three folds
but lost five on validation. The ensemble scored 977/1,066 and the gate
failed. [Metrics](../metrics/E067-all-member-kernel-v1/metrics.json)
