# E072 Top-two probability correction

D-E072. Use E062 control scores and the seven fold-held votes as a small
binary reranker on ambiguous examples. Select on fitting folds and score
one fixed rule on validation. Spencer requested continued improvement and
Codex implements and runs this comparison.

The fitting-selected rule gained five across the fitting folds and lost
seven on shared validation. It scored 975/1,066 and was not promoted.
[Metrics](../metrics/E072-top-two-residual-v1/metrics.json)
