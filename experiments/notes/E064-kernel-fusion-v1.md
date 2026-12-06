# E064 Kernel fusion on cached large encoders

D-E064. Fit fixed joint kernel classifiers across large encoder feature blocks
on the E062 fitting folds and blend at most one selected candidate with E062.
Spencer requested continued improvement and Codex implements and runs the
experiment. No new backbone training or official test scores enter selection.

The selected 30% three-block RBF blend gained 12 fitting hits (+2, +8, +2)
but scored 977/1,066, down from 982 for E062. It fixed one validation error
and introduced six. The gate failed and the export was skipped.
[Metrics](../metrics/E064-kernel-fusion-v1/metrics.json)
