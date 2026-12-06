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
