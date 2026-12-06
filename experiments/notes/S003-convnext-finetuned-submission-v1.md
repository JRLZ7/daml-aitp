# S003 — Independent fine-tuned ConvNeXt submission candidate

Date: 2026-12-03. Decision: D-S003. Status: requested; verification/inference pending.
User explicitly requested a submission CSV for the approximately 89% model.
Codex executes locally in Spencer's checkout. No Kaggle upload is requested.

Take an immutable copy of the current selected E015 checkpoint before inference,
because the ten-epoch training process is still running. At request time the best
is fine-tuning epoch 3: 950/1066 = 89.1182% local validation accuracy. Epoch 4 did
not improve it. This model is independently initialized from the pinned permitted
ImageNet source and locally trained frozen head; no Jason scene checkpoint.

Verify the copied checkpoint on the full committed validation split and compare
all labels/probabilities with its recorded predictions. Then run src.predict
against local data/ and archive the exact CSV under submissions/final/. Require
1340 unique predictions in exact sample order, exactly id,label columns, valid
class strings and finite model probabilities. Record input/checkpoint/CSV hashes,
actual selected epoch, commands and source provenance. No refitting, test-image
selection, manual test labeling or test-label recovery. Keep S001/S002 unchanged.

Inference artifact S003 is separate from the ongoing E015 training outcome; later
epochs must not silently replace this submission or its saved checkpoint copy.

## Completed inference and verification — 2026-12-03

Generated `submissions/final/convnext_finetuned_E015_epoch3_S003.csv`: exactly
1,340 unique IDs in sample order, exactly id,label columns, no missing values,
all labels from classes.csv. src.predict checked all probabilities finite and
their complete shape before writing. No Kaggle upload/score is claimed.

The immutable epoch-3 checkpoint reproduced every validation label and every
stored probability exactly (maximum absolute difference 0.0), retaining
950/1,066 = 89.1182% local validation accuracy. This is not a Kaggle measurement.

- Snapshot: outputs/S003-convnext-finetuned-submission-v1/checkpoint_snapshot.pt
- Checkpoint SHA256: `84b820559671c79364088d60169b803d9d313ff5d04b3f9dd98c1b7ff3901e0f`
- CSV SHA256: `a275c368227b4b306d00aeae34d2a74fbc25f30832989d57b17d8ce71b313d76`
- Compact metadata/verification: experiments/metrics/S003-convnext-finetuned-submission-v1/
- Original metadata, byte-identical CSV backup and exact inference source snapshot
  remain under the local S003 output directory. All four current manifest hashes
  match the committed split metadata. Inference dependency hashes remained unchanged.

Commands actually executed (CPU, batch8):

```powershell
.\.venv\Scripts\python.exe -m src.evaluate --checkpoint outputs/S003-convnext-finetuned-submission-v1/checkpoint_snapshot.pt --data-dir data --output-dir outputs/S003-convnext-finetuned-submission-v1/validation_recheck --device cpu --batch-size 8
.\.venv\Scripts\python.exe -m src.predict --checkpoint outputs/S003-convnext-finetuned-submission-v1/checkpoint_snapshot.pt --data-dir data --output submissions/final/convnext_finetuned_E015_epoch3_S003.csv --device cpu --batch-size 8
```

The output paths now exist; choose new output paths for a reproduction. The two
task-owned training jobs were temporarily suspended to prioritize test inference
and resumed afterward, with PID/create-time guards. Their wall times include
this pause and cannot be compared directly with uninterrupted runs. Codex created
and verified this artifact at Spencer's request; no other contribution inferred.
