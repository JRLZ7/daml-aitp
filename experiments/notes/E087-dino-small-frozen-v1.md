# E087 DINO small frozen features

D-E087. Verify the pinned ImageNet-1k-only DINO source and benchmark the
last-four-token plus final patch-mean features before using the shared image
split. Spencer requested continued improvement and Codex audits and runs it.

The pinned ImageNet-1k DINO feature pipeline passed an exact offline reload
and took 17.18 minutes to extract the split. The frozen head scored
851/1,066 at epoch 12. [Benchmark](../metrics/E087-dino-small-frozen-v1/benchmark.json)
[Validation metrics](../metrics/E087-dino-small-frozen-v1/metrics.json)
