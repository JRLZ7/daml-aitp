# E079 Fixed Swin Large linear SVM

D-E078. Fit the same calibrated linear SVM used by the comparable frozen
large encoders. Spencer requested continued improvement and Codex runs the
matching shared-split comparison.

The fixed SVM converged and reproduced probabilities exactly on load. It
scored 949/1,066 on shared validation and 3,787/4,261 in fitting CV.
[Metrics](../metrics/E079-swin-large-svm-v1/metrics.json)
