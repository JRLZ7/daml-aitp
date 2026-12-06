# E017-deit3-independent-v1

Date: 2026-12-03. Decision: D-E017. Status: predeclared, no result yet.
Codex implements/executes in Spencer's checkout under the user's instruction to
implement the ensemble/fine-tuning plan without Jason's checkpoints.

Recover the missing DeiT probabilities by independently reproducing its frozen
head training from the original pinned ImageNet weights. No Jason scene checkpoint
or probability file is used. Reference: E013-deit3-frozen-v1 (924/1066), same
identifier/revision as src.timm_models, same published deterministic 384px policy,
shared 4261/1066 split, classes.csv order, seed42, 30-epoch AdamW head recipe.
Only local data path/environment and CPU resource allocation differ: two CPU
threads while E015 uses four, batch8, no workers. No architecture/weight search,
augmentation, test inference, manual test labeling or Kaggle upload.

Reserve this ID and E014-equal-ensemble-v3 before parallel execution. Separate
output directories; original E013/E014 records remain unchanged. Fit only on fitting
IDs, retain all source hashes, frozen-encoder digests, feature/cache provenance,
full validation probabilities and standalone weights. Save exact launch source
snapshot since the task branch is dirty. Full-image reload will be checked.

Then evaluate exactly 50/50 probabilities of E015's independent frozen ConvNeXt
control and this model, regardless of DeiT's score. This completes the intended
two-backbone comparison using new local reproductions rather than invented or
recovered confidences. Compare with both historical and local component scores.

Execution timing qualification: this process was temporarily suspended alongside
E015 to prioritize the user's S003 submission inference, then resumed with
PID/create-time guards. Its wall time includes this deliberate pause.

## Completed outcome - 2026-12-03

Completed 30 epochs; selected epoch 18, 924/1066 (86.6792%). Frozen encoder digest unchanged. Independent full-image reload matches every label, maximum probability difference 2.08e-6. Codex executed and verified at Spencer's request; no Jason-trained checkpoint used. Local metrics.json and verification.json preserve evidence.

