# E102 — one complete V2 full-network epoch under deadline budget

2026-12-05. Jason explicitly requested finishing fine-tuning after calibration.
Approximately35 minutes remained when this shorter experiment was declared.
The original matched3-epoch E025 plan cannot be claimed complete from this run.
Use one fixed epoch from exact E021b0884764...7204a, full87.76M trainable parameters.
Reuse E025 head-control epoch1 (950 correct) only if configuration/source, actual
per-ID augmentation/order hashes and optimizer-step count match exactly. No
optimizer resume: full treatment starts freshly from E021, not interruptedweights
or all-dataS003. New run ID/output, preserve all prior runs.

Same seed42, RRC224scale.7–1ratio.8–1.25, flip.5,mildjitter;384squash validation.
AdamW head1e-4,encoder1e-5,decay.01,norm/bias no decay,smoothing.1,clip1;micro4
accumulate8,effective32 incltail. Parent eval and sourcehash checks first. Changing
totalepochs3->1 does not change epoch1 LR: cosine multiplier at epoch0 is1 for
both. No second epoch/learning-rate grid in this shortened experiment.

Require standalone>=967 (+3 over964), better than preserved control, and full
saved-model image reload before candidate use. If eligible, test exactly80%
S010+20% adapted V2, uncalibrated, requiring985 (+3) overS010. Calibration learned
for the frozen head is not silently transferred to the adapted encoder.
No test export without the blend gate, matching inputs and reload verification.
No late Kaggle upload if the stated deadline expires. Codex executes under Jason
direction. Negative or resource/deadline interruption remains recorded.

## Outcome — 2026-12-05

Completed the one declared full-network epoch: 940/1066 (88.1801%), below
parent964 (90.4315%) and matched head-control950 (89.1182%). Corrected15 and
regressed39 versus parent; corrected16 and regressed26 versus control. NLL .42994
versus parent .36494. Reject this recipe. Candidate gate failed, so the conditional
S010 blend, test export and any new submission were not run. No extra epoch/grid.

All87,761,475 parameters trainable. Exactly134 optimizer steps, no AMP skips.
Actual image augmentation and order hashes match preserved control exactly;
control checksum matches the immutable interruption record. Encoder and head
changed as intended. Independent saved-model evaluation on all1066 actual images
reproduced every label and probabilities within1e-5. No test-image inference.
Source d5e6e1b820bb62ea35e989e16c4d0a9340776b91, clean at launch. Original source
snapshot retained. CPU thread cap was not explicitly applied by this wrapper,
leaving PyTorch defaults; it was configured as4. Actual matched input hashes and
MPS optimizer steps still verify. Future wrapper now applies/captures the limit.

The original3-epoch E025 comparison remains incomplete; this is a separately
declared one-epoch result under the deadline budget. Codex implemented/executed
under Jason's direction. No inference that all fine-tuning methods fail. Preserve
S010 as final choice; Spencer is handling the Gradescope package per Jason.
