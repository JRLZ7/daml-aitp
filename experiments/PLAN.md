# Experiment plan

## December 3 implementation queue

E014-equal-ensemble-v1 tests equal E013 ConvNeXt/DeiT probability averaging.
Local tracked CSVs contain only labels/confidence; the command must reject these
and record a failure, rather than invent probabilities. Full source distributions
are required to measure the ensemble. No weight search.

E015-convnext-independent-v1 proceeds without Jason's checkpoints: pinned ImageNet
ConvNeXt, independent E013-style frozen-head control, then 10 fixed epochs adapting
the final encoder stage and head. Cache deterministic frozen-prefix activations
for CPU execution. See D-E015, configs/convnext_finetune.yaml and both E015 notes.
Keep the committed split and class order. These are planned comparisons; only
executed outcomes belong in results.csv. Confirmation remains separate work.

E016-local-equal-ensemble-v1 will average the E015 frozen control and fine-tuned
probabilities 50/50 after both are available, regardless of their scores. This
separate within-backbone comparison needs no Jason checkpoint; it does not claim
to measure the unavailable ConvNeXt/DeiT ensemble. No weight tuning.

E017-deit3-independent-v1 now recreates the missing frozen DeiT probabilities
from the pinned ImageNet source using the fixed E013 head recipe. Two CPU threads
limit contention with E015. E014-equal-ensemble-v3 will test the originally planned
50/50 two-backbone average using this local reproduction and the independent
ConvNeXt control, regardless of the reproduced DeiT score. See D-E017 and notes.

This plan was drafted before the first model run. E001 and E009 are completed:
see the [baseline](notes/E001-seed42-v1.md) and
[regularization](notes/E009-regularization-v1.md) notes for measured results.
Other proposed improvements remain hypotheses until separately tested.

## Where we can earn an advantage

Our proposed focus is to preserve useful room context, identify which visual
evidence models miss, and spend compute on changes that fix those errors.
AI can help generate code; the team must choose questions and assess evidence.

1. **Make comparisons trustworthy.** Use the same split and inference transforms
   for controlled comparisons. Save exact configs and individual predictions.
2. **Study validation failures.** After the baseline, inspect a reproducible sample
   of correct/incorrect validation examples. Group errors by confusion pair,
   lost room context, small-object detail, lighting, and ambiguous categories.
   Save notes; do not infer failure patterns from anecdotes alone. Do not manually
   relabel data or use test-image inspection to recover answers.
3. **Test whole-room and object evidence.** Begin with gentler crops or a
   whole-image view, then resolution. If justified, compare a simple classifier
   on concatenated global and pooled local ImageNet features. Keep the encoder
   and data source fixed so we can attribute the change to views/pooling.
4. **Choose ensemble partners by measured benefit.** Compare each model's accuracy,
   prediction disagreement, and corrections/regressions. Start with equal-weight
   probability averaging; align class order. Disagreement alone is not a gain.
5. **Confirm finalists.** Reuse frozen choices on an additional predeclared split
   or a small cross-validation comparison using provided labeled data only.
   A different training seed tests optimizer variability; a different split
   also tests sensitivity to validation examples. Record both separately.

## Initial experiment queue

Experiment IDs describe planned comparisons. E001 and E009 are completed;
E002–E008 remain planned. Fix exact configs and checkpoint sources
before running. Keep the baseline, architecture, and preprocessing comparisons
separate where possible.

| ID | Question | Main change | Evidence to retain |
| --- | --- | --- | --- |
| E001 | How useful are frozen ImageNet features? | ResNet-50 + trained linear head | Accuracy, timing, predictions, source/checksum |
| E002 | Does adapting the encoder help? | Fine-tune E001 encoder | Same split; compare with E001 |
| E003 | Does another backbone help? | ImageNet ConvNeXt-Tiny, matched input policy | Compare with E002; log training recipe differences |
| E004 | Are crops removing needed scene context? | Change crop/context policy on selected model | Accuracy plus per-class and paired-error differences |
| E005 | Is fine detail limiting recognition? | Increase resolution on same model | Accuracy gain versus memory/runtime |
| E006 | Do global and local views complement each other? | Whole-image + pooled local features | Ablate global-only/local-only/combined; cost |
| E007 | Do two trained models complement each other? | Equal-weight probability ensemble | Accuracy, corrections, regressions, inference cost |
| E008 | Do finalist gains persist? | Predeclared confirmation split/seeds | Same frozen choices on additional comparisons |
| E009 | Does head regularization help? | Four fixed L2 strengths on cached E001 features | Convergence, loss, paired errors, exported checkpoint |

E006 is optional: proceed only if error analysis and compute justify it. When
testing changes together, describe the result as a combined recipe rather than
attributing all gains to one component. No target accuracy is promised.

## Evidence and stopping rules

- Add a dated decision entry before a consequential choice and link its run IDs.
  Before each run state the hypothesis, reference run, changed factors, and how
  the outcome would affect the next choice.
- Record all completed runs, including negative results; retain failed-run notes
  with a failure reason. Do not silently replace a run's configuration or metrics.
- One extra correct image is about 0.094 percentage points on 1,066 examples.
  A few examples' improvement is a candidate for confirmation, not decisive proof.
  Paired resampling can help describe uncertainty but does not remove bias from
  repeated tuning on the same validation set.
- Repeatedly inspect validation results with care. An additional split drawn from
  these same labeled records is confirmation, not a fresh independent test set.
- If context/resolution changes do not give repeatable gains, return to the best
  simple recipe. Do not build a complex feature pipeline just to be different.
- Keep test data out of fitting, augmentation tuning, label review, and feature
  normalization statistics. Use it only for automated input checks and final
  inference. Public leaderboard performance is a secondary check.
- Retain a runnable single-model solution before experimenting with ensembles.
  Reserve time before the deadline for final inference and package verification.

## Reading and source provenance

These are methodological references, not permission to reuse scene-trained
weights or published answers. Use the provided labeled data for all learning;
record the exact training data and identifier of every pretrained checkpoint.

- [PyTorch transfer learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html): frozen features versus encoder fine-tuning.
- [Torchvision models and weights](https://docs.pytorch.org/vision/stable/models.html): candidate ImageNet checkpoint metadata and transforms.
- [A ConvNet for the 2020s](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.html): ConvNeXt architecture reference.
- [Multi-scale Orderless Pooling of Deep Convolutional Activation Features](https://arxiv.org/abs/1403.1840): motivation for testing complementary global/local representations. Our proposed simple pooling experiment is not a reproduction of that method.

E009 is executed before encoder/preprocessing changes as an inexpensive diagnostic.
See [the predeclared suite note](notes/E009-regularization-v1.md) for its fixed grid
and selection rule.

E009 outcome: no candidate exceeded E001; retain the baseline and proceed to
validation-error review and controlled context experiments.

## E011 — current preprocessing task

Run a fresh center-crop control and a whole-image letterbox treatment with the
same frozen ResNet-50 and 30-epoch head recipe. See the two E011 run notes and
D013. New ResNet-50 fine-tuning is deferred; existing Spencer ResNet-18 work is
preserved. Do not combine augmentation, resolution, or fine-tuning into E011.

E011 outcome: center control exactly reproduced E001; padding reached 77.20%
versus 77.77%, with 57 corrections and 63 regressions. Keep center cropping.
Do not add further view/resolution settings to the completed comparison. New
preprocessing or fine-tuning work needs its own hypothesis, config, and run IDs.


## E013 — stronger frozen ImageNet backbone screen

Run the fixed ConvNeXt-Base and DeiT-III Base ImageNet-22k -> 1k checkpoints on the
existing shared split with the E001 head recipe. See D-E013 and the two E013 notes.
This supersedes the initial E003 tiny-backbone proposal for this task; compare
complete pretrained setups including their published evaluation transforms.
No fine-tuning or ensemble is bundled into the screen. Preserve E012's separate PR.


E013 completed on 2026-11-30: ConvNeXt 88.84% (947/1066), DeiT 86.68% (924/1066),
versus frozen ResNet50 77.77%. Both pass saved-checkpoint and unchanged-encoder
verification. Keep ConvNeXt; a separately predeclared equal-weight ensemble
and fresh-split confirmation are sensible next questions. No ensemble, extra
resolution sweep, fine-tuning, test inference or leaderboard upload ran here.
