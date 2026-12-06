# E052 ConvNeXt V2 Large linear SVM

D-E052. Codex runs this comparison for Spencer's 95% test accuracy goal. Fit
the E046 linear SVM recipe to the E051 frozen features. Use C=1, standardization
followed by L2 normalization, and sigmoid calibration. Reuse the seed-42 fitting
folds and committed validation split. This fixed transfer checks whether the new
encoder improves on a matched classifier. No test scores enter the comparison.

Completed with 964/1,066 (90.43%), nine more correct than E046. Saved classifier reload matched cached probabilities. Actual-image confirmation has started.
