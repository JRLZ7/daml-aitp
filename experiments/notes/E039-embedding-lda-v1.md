# E039-embedding-lda-v1

Pre-run,2026-12-04. D-E037. Codex at Spencer's ongoing >=92% and discriminant-analysis
requests. Fixed StandardScaler + LDA(lsqr,shrinkageauto) on concatenated per-image
unit-L2 frozen ConvNeXt/EfficientNetV2/DeiT384/ViT embeddings,3840coordinates.
One fit, no parameter search. Fit only shared fitting4261 rows; evaluate once on
committed validation1066. CPU2 after E038 full-image verification. Same source
hashes/class order/split as E038; no new/resumed backbones or test data. Export
compatible multi-encoder bundle, joblib parity, and run reloaded LDA on E038's
hashed actual fresh-image feature blocks with full provenance/ID/dimension checks.
Earlier probability-LDA used three models'198 scores, so this is a different
input representation, not a claimed causal method improvement. No gain claimed
before execution; repeatedly inspected validation is not an independent test.

Completed:943/1066 (88.4615%), no warnings. Corrects16/regresses39 versus E037,
net-23. This fixed direct-embedding LDA does not improve the best ensemble or the
joint-feature SVM. All fresh-image-output provenance/ID/class/dimension checks
pass, and the reloaded LDA matches every cached label; max probability difference
2.606e-6. Origin SVM bundle3bcfc6f5277545ac4673af85adb74bb292c2c21368780e7cbffe1819691fd003;
new LDA bundle043b02b7298b09ef565985fd387af7eb0ed4fedb366af88fd59697b8f5f18d30.
Actual runtime1.10minutes including export/verification, CPU2. Codex implemented,
ran and verified. Preserve E037966; next declared test is additional image
context (E040), while E034 mixup continues. No new/resumed backbone or test use.
