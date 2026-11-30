# E012 — ResNet50 last-block fine-tuning versus matched head continuation

Date planned: 2026-11-30. Initial status: predeclared. Completed; measured outcome below. Decision D-E012.
Jason requested execution; Codex implements and executes the local suite.
Other members' contributions are not inferred. Previous Spencer ResNet18 work
is a separate historical experiment and remains unchanged.

## Question and reference

Does adapting ResNet50 layer4 improve over continuing to optimize the same head?
E001 is the reference: frozen ImageNet ResNet50 V2, 829/1,066 (77.7674%) validation
accuracy. Both conditions independently load its full checkpoint, pinned by SHA-256
in configs/finetune_lastblock.yaml. Neither starts from the other's trained state.

## Fixed recipe, declared before execution

- Shared committed split, classes.csv order, original E001 center crop and normalization.
- No augmentation, new views, scaling, label smoothing, or test-data use.
- Five additional epochs, batch size 16, seed 42; identical shuffle generator per
  condition. Record a hash of actual image-ID order each epoch and compare it.
- AdamW, weight decay 0.0001; fresh independent optimizer states.
- Head learning rate 0.0001 for both; treatment layer4 learning rate 0.00001.
- Control fits only head; treatment fits head + layer4 parameters, including its
  BatchNorm affine parameters. All BatchNorm running statistics/buffers remain frozen.
- Both use real images for training/evaluation on the same chosen device. Do not
  replace the control with a differently batched cached-feature optimization.
- Keep earliest epoch on accuracy ties; select among trained epochs 1–5. Epoch 0
  verifies E001, but is not a trained-condition candidate. Retain E001 separately
  if additional training fails to improve validation accuracy.
- No extension of epochs, learning-rate search, augmentation, or policy changes
  in response to intermediate results. Save and report negative results too.

## Checks and interpretation

Initial full-image validation must reproduce E001 labels in each condition.
Verify unchanged early-layer parameters and all buffers in final and selected
states, with actual updates in the intended trainable layers. Record online
minibatch training metrics separately from selected-checkpoint full fitting accuracy.
Save full checkpoints, hashes, selected-epoch predictions/probabilities, histories,
loss/accuracy, timing, environment, class order, source lineage, and paired errors.
Reload both selected checkpoints on actual validation images to verify predictions.

The suite captures code provenance at launch before result rows are appended.
Matched control isolates encoder adaptation better than comparing only with E001;
accuracy selection still reuses the small validation set. Paired bootstrap
intervals are descriptive, not independent-test or selection-corrected estimates.
Confirm promising results before final selection/retraining on all labeled images.

## Command

```bash
python -m src.finetune --config configs/finetune_lastblock.yaml --owner "Codex (AI-assisted local execution)"
```

Outputs: outputs/E012-resnet50-lastblock-v1/, with separate -head-control and
-layer4 run IDs and register rows. Do not reuse these IDs/directories.

## Outcome

Executed the two full five-epoch conditions on 2026-11-30 using Apple MPS and
code commit `1ca7252a02c20889b8003b5ef7316cea1a8cd98f`, with a clean working tree
at suite launch. The original source checkpoint SHA-256 was verified for each
independent warm start. No settings were changed or training extended after results.

| Model | Correct / 1,066 | Validation accuracy | Validation NLL | Selected epoch | Full fitting accuracy |
| --- | --- | --- | --- | --- | --- |
| E001 reference | 829 | 77.7674% | 0.7972 | 30, original head stage | 99.7888% |
| Head-only continuation | **832** | **78.0488%** | **0.7892** | 4 of 5 extra epochs | 99.8592% |
| Layer4 + head | 829 | 77.7674% | 1.0275 | 2 of 5 extra epochs | 100.0000% |

The head-only run took 6.540 minutes; layer4 took 8.927 minutes, including full
initial/selected validation and selected-checkpoint fitting passes. These are
observed local runtimes, not controlled hardware benchmarks.

## Decision and interpretation

Do not adopt this layer4 recipe as an improvement. The best layer4 checkpoint
corrected 33 control mistakes and regressed on 36 (-3 net, -0.2814 percentage
points). Its descriptive paired interval versus control spans about -1.78 to
+1.31 percentage points and is not corrected for model/checkpoint selection.

Head continuation is the highest recorded point estimate here, but it corrected
only five E001 errors and regressed on two (+3 net). Its descriptive interval
versus E001 spans approximately -0.19 to +0.75 percentage points. Retain it as a
provisional candidate, keep E001 as the historical reference, and do not claim
that this tiny selected gain establishes better unseen-data generalization.

Layer4 fitting accuracy reached 100%; its validation NLL increased from 0.9176
at epoch one to 1.3106 at epoch five while accuracy did not improve over control.
At the selected checkpoints, mean confidence on incorrect validation predictions
was 0.7402 for layer4 versus 0.5439 for head-only. This is consistent with greater
overconfidence/overfitting under this specific no-augmentation recipe. It does
not show that all fine-tuning methods fail or identify a unique causal mechanism.
Changing augmentation, layer depth, or learning rates needs a separate plan/run.

## Actual verification

- 22 unit/source checks passed before execution.
- Both conditions' epoch-zero labels reproduced E001 (829/1,066).
- Actual shuffled ID sequences match across all five epochs.
- Head-only: all 318 encoder tensors stayed unchanged; only head weight/bias changed.
- Layer4: 288 frozen state tensors, including all BN running statistics/counters,
  stayed unchanged; exactly the intended layer4/head parameter tensors changed.
- Selected full checkpoint hashes verified; reload on actual validation images
  reproduced every predicted label and probability for both conditions on MPS.
- Full-image evaluation and inference use the checkpoint's saved class order and
  center-crop policy. Original E001 and all prior results remain unchanged.

Full artifacts/weights/environment: `outputs/E012-resnet50-lastblock-v1/`.
Compact reports: `experiments/metrics/E012-resnet50-lastblock-v1/`.
Each condition has its own checkpoint/hash, history, predictions/probabilities,
per-class/confusion summaries, trainable-name list, and run-register row.
The reported epoch numbers are relative to E001, not new training from ImageNet.

No competition-test inference, Kaggle upload, extra epoch, parameter search, or
all-data final retraining was performed in E012.

## Confirmation and final-delivery implications

Before claiming a small gain, compare frozen choices on an additional split.
That requires rebuilding the warm-start head using only the new fitting IDs;
reusing E001 for a new split can leak its original fitting examples into that
new validation set. A second split checks stability; it is not a wholly untouched
independent test after repeated model development on the same labeled dataset.

Final inference needs only the selected complete checkpoint, not its parent
file. Reproducing this exact training experiment requires the pinned E001 parent;
share it within the team/instructors through an appropriate asset location.
A rebuilt stochastic parent may have a different checksum: use a fresh config
and run ID rather than changing historical artifacts or pretending it is E001.
