# E015-convnext-large-frozen-v1

Date: 2026-11-30. Decision: D-E015. Status: predeclared, not yet measured.
Jason authorized these next experiments. Codex implements and executes them on
Jason's Mac; no unobserved member contributions are assigned. Retain AI disclosure
and review/understand submitted code.

Hypothesis: frozen ConvNeXt-Large improves over frozen ConvNeXt-Base.
Use convnext_large.fb_in22k_ft_in1k, pinned revision
dc2e53fad264aa1fb4e5940e0d1c9b79ac6e0854. Model card documents ImageNet-22k
pretraining then ImageNet-1k adaptation by the original paper authors:
https://huggingface.co/timm/convnext_large.fb_in22k_ft_in1k
No scene-trained checkpoint or external scene labels.

Use the same published 288-pixel deterministic test transforms, shared split,
seed42 and E013/E001 head recipe: frozen/eval encoder, no augmentation,
CPU linear head, AdamW lr0.001 decay0.0001, batch128, 30 fixed epochs,
maximum validation accuracy with earliest tie. Extraction batch 8, MPS,
workers0, CPU threads4. Compare to Base and the fixed E014 ensemble descriptively.
Large uses a wider encoder and 1536-dimensional features versus Base 1024;
this tests the whole larger pretrained representation, not parameter count alone.
No learning-rate/regularization/resolution sweep, extra epochs, fine-tuning or
new Large-based ensemble in this run. Save source/config/model-card hashes,
features, full standalone weights, environment and probability CSV.
Require unchanged encoder digests and full-image saved-checkpoint verification.
Negative/failed outcomes remain recorded; resource changes require a new run ID.

Use the existing 4,261 fitting/1,066 validation IDs and classes.csv order. No test
fitting, manual test labeling, Kaggle upload or new-split confirmation. Both
experiments run regardless of the first score; do not expand settings afterward.

## Measured outcome — 2026-11-30

Completed all 30 epochs; selected epoch 14 by the predeclared rule.
Validation: **946/1066 (88.7430%)**, cross-entropy
0.374638; selected fitting accuracy 99.9765%.
Total 8.8903 minutes; feature extraction
522.01s, head fitting 0.78s.
Source commit 5df60087f2250480646a357837ada5cc26f55af8, clean at launch.

Versus Base: corrected 29, regressed 30,
net -1, accuracy delta -0.0938 percentage points.
Descriptive paired bootstrap 95% delta [-1.5009, +1.3133] percentage points,
uncorrected for repeated validation/model/epoch selection.
Retain ConvNeXt-Base as the strongest measured single-model candidate.
No hyperparameter search, extra epochs or Large-based ensemble was added.
These are local validation results, not Kaggle or confirmation-split scores.

All encoder parameter/buffer digests match before/after. Independent full-image
reload reproduces all 1,066 validation labels; maximum probability difference
4.74e-06. Checkpoint SHA256:
`4b1bb78c56d4242f6c4f0fe8b8bbeba6a3160a2baeaf24871c52d65d3009e403`. Original source SHA256:
`e70c6c68fbd2bc7a4151f6004553116f0787dd9c08162fcfced6064f9fe77cee`. Complete weights/probabilities/features remain
ignored under outputs/E015-convnext-large-frozen-v1/; compact evidence is in experiments/metrics/E015-convnext-large-frozen-v1/.
Published preprocessing matches Base's 288-pixel policy; wider features and different
pretrained weights change together. No isolated parameter-count effect is claimed.

E014 was retained as a negative result: 940/1066 versus Base 947/1066. Both current
experiments completed as declared. No test inference, Kaggle upload, fine-tuning,
multiview run, new ensemble, confirmation split or all-data refit occurred.
Codex implemented/executed and documented these results under Jason's direction.

The one-image Base/Large gap is not evidence of a true generalization difference.
Retain Base given the point estimate and lower cost: feature extraction took
522s for Large versus 245s for Base in these runs (different timing conditions,
not a controlled hardware benchmark). Confirmation remains pending.
