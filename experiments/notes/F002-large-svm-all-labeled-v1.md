# F002 final refit of the Large SVM

After the E053 image verification passes, refit the fixed E052 classifier on all
5,327 labeled rows, using the same cached encoder and fresh stratified sigmoid
calibration folds. For the other five members use the existing F001 final-fit
checkpoints and their S007 test probabilities. Preserve the six-way equal vote.
The former validation rows are part of this final fit. Codex executes for Spencer.

Completed on 5,327 labeled rows. Calibration converged without warnings and the serialized classifier reproduced its fitting predictions exactly. No independent final-fit validation score.
