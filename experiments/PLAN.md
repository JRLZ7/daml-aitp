# Experiment plan

## Execution order and current decision

Experiment IDs identify questions. The ResNet-50 experiments followed this sequence:

| Order | Experiment | Evidence and decision |
| --- | --- | --- |
| 1 | [E001 frozen baseline](notes/E001-seed42-v1.md) | 829/1,066 (77.77%). Verified submission fallback. |
| 2 | [E009 head regularization](notes/E009-regularization-v1.md) | Best candidate 827/1,066. Retained E001. |
| 3 | [E004 whole-image framing](notes/E004-windows-whole-image.md) | 818/1,066. Retained E001 center cropping. |
| 4 | [E002 final-block adaptation](notes/E002-windows-layer4.md) | Completed after E004. Primary layer4 824/1,066 versus E001 829/1,066. Retain E001 as the submission fallback. Seed 43 was conditional on a primary gain and was not triggered. |

E010 reproduced the classical SVM (8.35%). E011/E012 reproduced the separate
ResNet-18 transfer and fine-tuning notebooks (65.38% and 68.20%); these runs
preceded E004. Their checkpoints are independent of the ResNet-50 series.

## E002 protocol

Start from the verified E001 Windows checkpoint. Apply its deterministic center
crop to the committed fitting and validation IDs. Run one fixed epoch of AdamW
at 1e-5, weight decay 1e-4, batch size 32, seed 42. Train layer4 and the head;
freeze earlier layers and all BatchNorm running statistics. Fit a matched
head-only continuation with identical minibatches and starting weights. Evaluate
both final states, report paired corrections and regressions against E001, and
compare them to each other. One epoch fixes the adaptation budget in advance
and avoids selecting an epoch on the validation set.

For any gain over 829, rerun both arms from E001 with shuffle seed 43. Keep E001
as the fallback unless the adapted model beats both comparators for both seeds
and the paired 95% bootstrap interval versus E001 excludes zero in both runs.
A repeat checks training-order sensitivity on the shared validation images.
A narrow or inconclusive difference requires additional split confirmation
before final model selection. Do not tune on competition test images.

## Open questions

E003 compares a new ImageNet backbone. E005 tests resolution. E006 explores
global and local features if errors justify the added cost. E007/E008 now cover the fixed-weight ensemble confirmation recorded below.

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

## E007/E008 fixed-weight ensemble confirmation

Following E002, the development split gave 845/1,066 for a 50/50 mean of the E001 and E004 probabilities. The [predeclared protocol](notes/E007-E008-ensemble-confirmation.md) fixes split seed 2027, training seed 42, the two head-training budgets and the decision rule before execution.

Center crop 819/1,066, whole image 828/1,066, equal average 846/1,066. The ensemble corrected 37 and regressed on 10 versus center crop (+2.53 percentage points; descriptive 95% interval +1.31 to +3.85). The fixed ensemble met the promotion rule and is the preferred recipe for final submission preparation.
