# E021-convnextv2-frozen-v1

Date: 2026-12-03. Decision: D-E021. Status: predeclared before any V2 score.
Codex implements/executes at Spencer's request for different models and a better
score under a few-hour CPU budget. Keep E020's six classifiers and all prior runs.

One frozen ConvNeXt V2 Base screen, not a bigger-model fine-tuning sweep. Exact
source: timm/convnextv2_base.fcmae_ft_in22k_in1k at immutable Hugging Face revision
9e250ed8f88b436472d2b24af26f82a8aa8c719d, resolved from the official Hub API.
Author model card: FCMAE pretraining on ImageNet-1k, then ImageNet-22k/1k
fine-tuning. No scene-trained or web-mixture checkpoint is used. Source:
https://huggingface.co/timm/convnextv2_base.fcmae_ft_in22k_in1k

Same committed split, class order, seed42 and fixed E013 AdamW head recipe:
30 epochs, lr.001, decay.0001, head batch128; highest validation accuracy with
earliest ties. Fully frozen/eval encoder, published deterministic test transform
(288px where provided), extraction batch8, two CPU threads, no augmentation or
test inference. Compare complete pretrained setups, not architecture in isolation.
Download/hash safetensors, model config and model card; save feature provenance,
unchanged encoder digests, standalone checkpoint and full-image reload parity.

Inspect early extraction timing. Do not continue this extra screen if its projected
completion threatens the few-hour window (approximately 20:00 Eastern from the
17:03 budget-profile anchor). Resource termination must retain a failed-run note;
never tune settings after seeing validation scores. Original E015/E017 continue.
No gain is promised. The +5-point target remains unachieved until actually measured.

Deferred before a model run: user subsequently supplied the explicit twenty-model
E022 list and retained the few-hour CPU limit. V2's offline construction support
was tested; no E021 training, checkpoint download or accuracy is claimed.
