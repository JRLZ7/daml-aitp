# E083 Full frames for high-aspect-ratio scenes

D-E083. Test whether retaining the full image gives the current large
encoders useful context on unusually wide or tall photos. Spencer requested
continued improvement and Codex implements and evaluates the comparison.

MaxViT-only full-frame averaging changed none of the 119 fitting labels.
Averaging both model views introduced one fitting error. Neither policy
qualified for validation, which reproduced the unchanged E062 labels.
[Fitting results](../metrics/E083-wide-frame-v1/selection.json)
