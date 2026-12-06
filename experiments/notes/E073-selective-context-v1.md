# E073 Selective long-axis crop context

D-E073. Evaluate two opposite long-axis crops at fixed confidence thresholds
on the E062 vote, using the same fitting fold SVMs. Spencer requested
continued improvement and Codex implements and executes this run.

MaxViT XL at margin 0.05 gained four fitting hits. The selected rule
introduced two validation errors with no fixes, scoring 980/1,066.
[Metrics](../metrics/E073-selective-context-v1/metrics.json)
