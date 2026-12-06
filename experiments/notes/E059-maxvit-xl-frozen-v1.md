# E059 frozen MaxViT XL

2026-12-05. Spencer requested this experiment after E058. Codex benchmarks the
pinned public ImageNet-21k checkpoint on 16 fitting images before running the
shared frozen trainer on CPU. Keep the published 224-pixel preprocessing, shared
split, and existing head recipe. Save pooled features for the fixed SVM.

Benchmark passed with 16 actual fitting images in 14.43 seconds, a projected extraction time of 80.09 minutes, 6.00 GiB peak process memory and 11.03 GiB available system memory after the pass. All 21,843 source logits loaded strictly and the extracted features were finite. Eight related model tests passed. The extraction controller has started.

Completed. The frozen head scored 962/1,066 or 90.24%. The extraction survived lid-triggered standby pauses and its recorded wall time includes the interruptions. The encoder state remained frozen.
