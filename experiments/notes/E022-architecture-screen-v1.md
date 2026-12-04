# E022 architecture screen

Date: 2026-12-03. Decision: D-E022. Status: requested; provenance audit pending.
User supplied twenty exact model/checkpoint identities and explicitly retained
the few-hour CPU limit: run what fits. Codex implements/executes in Spencer's
checkout. Preserve all earlier scores, source attribution and the S003 CSV.

The ordered requested catalog is src/backbone_catalog.py. Reuse the completed
exact ConvNeXt V1 result (947/1066); do not call the 224px ImageNet-1k DeiT
identical to the already-running 384px ImageNet-22k/1k DeiT. Similarly resnet50.a1
is not the existing Torchvision V2 checkpoint. Never silently substitute an
unavailable tag. Audit immutable revisions, model cards, exact model arguments,
weight-file formats and published transforms before fitting. Distilled sources
need teacher provenance; keep unresolved sources deferred rather than assuming
an architecture name establishes course compliance.

Use the fixed E013 frozen-head recipe, committed shared split and class order for
all completed runs. No validation-fitting normalization, split replacement or
test-based selection. Profiles use fitting images and no supervised fitting.
Profile before full weight downloads where possible. Run candidates in requested
order if their estimated extraction + full-image verification fits the remaining
budget (approximately 20:00 Eastern), allowing a safety margin and earlier jobs.
Record completed/failed/deferred/unavailable statuses separately; deferred models
have no invented accuracy. Child run IDs and pre-run notes are reserved before
each actual run. Record actual source/code/environment, hashes, unchanged encoder
and checkpoint reload evidence. This compares complete pretrained setups,
including different resolutions and source recipes, not architecture alone.

The proposed E021 ConvNeXt V2 screen is deferred in favor of this explicit list;
no E021 accuracy/run is claimed. No five-point gain is promised.

## Completed screen - 2026-12-03

All twenty catalog entries have a final status. Four new fits completed and passed full-image checkpoint verification: EfficientNetV2-M 946/1066; DeiT III 224 859/1066; EfficientFormer V2 818/1066; ShuffleNetV2 655/1066. ConvNeXt reused the verified 947/1066 control. Eleven setups were deferred by runtime estimates, BEiT deferred for unresolved tokenizer provenance. Swin failed strict checkpoint loading on attn_mask buffers; MobileNetV4 profiling failed pooled-feature shape validation; VGG profiling failed encoder-dimension validation. These are implementation compatibility failures, not measured accuracy results. No retries or overnight jobs launched. Codex audited, implemented, executed and verified the screen at Spencer's request. Status and comparison are archived in experiments/metrics/E022-architecture-screen-v1. At the final OS audit no Python processes remained running. None improved on E015 fine-tuning or E020 linear SVM (both 951/1066, 89.2120%).

