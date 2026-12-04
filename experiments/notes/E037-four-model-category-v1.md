# E037-four-model-category-v1

Pre-run, 2026-12-04. D-E035. Codex at Spencer's current-model improvement request.
Add already completed frozen ViT (E023 checkpoint da32066e6cbac9cc35ac466c9d913c8120230398b703e46bb27edaa4d33e9b05)
to E028's ConvNeXt SVM/EfficientNetV2/DeiT384 ensemble. Same fitting-only3-fold
category reliability rule prior32,power4; original heads18epochs, new ViT25epochs,
SVMoriginalC1+unit-L2+inner3-fold sigmoid calibration. No outer validation epoch
selection. Compare four-member equal/weighted predictions, then full-image reload.
CPU2,verificationbatch4 alongside existing fine-tuning; no new/resumed backbones,
test fitting, or validation weight search. This tests new member information,
not more classifiers on unchanged inputs. Existing E028 and training queues stay
intact. No gain claimed before execution; main validation is repeatedly inspected.

Completed: equal962/1066 (90.2439%), weighted966/1066 (90.6191%). Weighted corrects
4/regresses0 versus the matched equal ensemble; versus E028 it corrects20 and
regresses12, net8. This is the new verified best on the repeatedly inspected
shared validation, not an independent test result. All four fresh-image member
labels and both ensemble labels match; maximum probability difference2.856e-6.
No convergence warnings. Ordered weights, checkpoint/source hashes, fitting fold
records, diagnostics and fresh-image proof are preserved locally; compact reports
are archived under experiments/metrics/E037-four-model-category-v1. Codex
implemented, ran and verified at Spencer's request. E023 remains paused; E038
joint-feature SVM is now fitting. Target981correct is not yet reached (gap15).
