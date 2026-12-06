# E016-local-equal-ensemble-v1

Date: 2026-12-03. Decision: D-E014 (fixed equal probability averaging).
Status: predeclared before local control/fine-tuning scores are available.
Codex executes at Spencer's request to implement the ensemble/fine-tuning plan.

The intended E013 ConvNeXt/DeiT pair cannot be evaluated locally without missing
probabilities. Separately evaluate a 50/50 ensemble of the independent E015 frozen
ConvNeXt control and its final-stage fine-tuned candidate once both exist, regardless
of which scores higher. This is a new within-backbone ensemble, not a reconstruction
of the E013 pair. No extra fitting, calibration, weight search or test inference.

Inputs: outputs/E015-convnext-independent-v1-control/val_predictions.csv and
outputs/E015-convnext-independent-v1/val_predictions.csv. Same committed split,
class order, full probability validation, source hashes. Report comparisons with
both local components and the historical 947/1066 reference. Do not assume these
closely related models benefit from averaging. Keep both single checkpoints.

## Outcome — 2026-12-03

Codex executed the predeclared comparison: 949/1066 (89.0244%), versus frozen
947/1066 and fine-tuned 951/1066. Averaging corrected 10 and regressed 8 relative
to the frozen reference. It did not beat the fine-tuned model. No weights were
searched and no test data used. Full probabilities, input hashes, metrics and
source snapshot are local under outputs/E016-local-equal-ensemble-v1; the
completed row is in results.csv.
