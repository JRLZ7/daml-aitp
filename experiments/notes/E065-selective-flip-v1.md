# E065 Selective horizontal-flip inference

D-E065. Retain E062 weights, test view averaging for one or both large
encoders in close calls, and score a single fitting-selected rule. Spencer
requested continued improvement and Codex implements and runs this test.

Both encoders at margin 0.05 improved the fitting total by two. The rule
routed 19 validation rows and introduced two errors, scoring 980/1,066
versus 982 for E062. No export passed the gate.
[Metrics](../metrics/E065-selective-flip-v1/metrics.json)
