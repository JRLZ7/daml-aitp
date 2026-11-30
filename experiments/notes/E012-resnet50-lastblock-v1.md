# E012 — ResNet50 last-block fine-tuning versus matched head continuation

Date planned: 2026-11-30. Status: predeclared, not yet executed. Decision D-E012.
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

Pending execution. No measured fine-tuning gain is claimed in this pre-run note.
