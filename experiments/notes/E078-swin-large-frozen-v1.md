# E078 Swin Large frozen image features

D-E078. Benchmark the pinned original Swin Large checkpoint and use its
published 224-pixel transform and the shared split. Spencer asked for
continued improvement and Codex audits and runs the experiment.

The initial preflight found old attention buffers. The official timm Swin
filter removed only those buffers, then strict loading and the 16-image
benchmark passed. E078 extracted features in 29.40 minutes and scored
949/1,066 at epoch 18. [Benchmark](../metrics/E078-swin-large-frozen-v1/benchmark.json)
[Metrics](../metrics/E078-swin-large-frozen-v1/metrics.json)
