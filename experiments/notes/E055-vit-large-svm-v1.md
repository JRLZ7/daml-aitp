# E055 ViT Large linear SVM

D-E054. Apply the same fixed C=1, standardization then L2 normalization and
sigmoid calibration recipe used by E052 to the new ViT Large features. Use
the three established fitting folds and no test data. Codex implements and runs.

Completed with 939/1,066 (88.09%). The saved fixed SVM reproduced cached validation probabilities on reload.
