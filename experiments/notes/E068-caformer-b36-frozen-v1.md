# E068 CAFormer B36 frozen encoder

D-E068. Benchmark the pinned ImageNet-only CAFormer 224 source before
extracting all shared-split features. Record benchmark cost and original
checkpoint compatibility. Spencer requested continued improvement and
Codex reviews the source and executes the run.

Verified the published checkpoint digest and strict reload. The CPU run
completed in 20.72 minutes and reached 952/1,066 at epoch 26.
[Benchmark](../metrics/E068-caformer-b36-frozen-v1/benchmark.json)
[Validation metrics](../metrics/E068-caformer-b36-frozen-v1/metrics.json)
