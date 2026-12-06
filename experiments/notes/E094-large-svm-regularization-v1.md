# E094 Regularization for the two strongest frozen-feature SVMs

D-E094. Keep the E077 venue rule and test two regularization settings for
the existing large ConvNeXt and MaxViT classifiers. Spencer requested
continued improvement and Codex implements and evaluates the fold-held
comparison.

None of the four fixed alternatives beat the original C=1 on the fitting
folds. Validation reproduced all E077 decisions and scored 983/1,066.
[Fitting results](../metrics/E094-large-svm-regularization-v1/selection.json)
