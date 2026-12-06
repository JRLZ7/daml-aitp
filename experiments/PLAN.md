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

## Current priority override - 2026-12-03

Spencer explicitly instructed not to resume outstanding E023 backbones. Keep its
worker suspended (resume_authorized=false in the local pause record). This
supersedes earlier resume-after-SVM/ensemble notes. BEiT remains provenance-deferred.
The target is >=92% on the committed validation split, >=981/1066 correct.

Completed: E015 fine-tuning and E020 SVM both951; E024 settings950; E026 tuned-feature
SVM946; E027 fixed hard/soft voting956; E028 fitting-OOF category weights958
(matched equal952); E029 LDA951/QDA938; E030 fixed logistic952. Full-image or fresh
image-output verification passed. Main validation is repeatedly inspected, not an
independent test estimate. No test fitting or new submission was performed here.

Active next: E031 four reproducible fitting augmentations plus original center
prefix cache; E032 regularized stage3/head training, at most20 epochs with target
stop, followed by fixed center/flip TTA and fixed 50/50 combination with E028.
D-E031 documents recipe, target, tradeoffs and no-resume override. These new gains
are unmeasured until the runs execute. Codex performs implementation/execution.

2026-12-04: E031 cache completed with five fitting views and center/flip validation
views; all source/hash/parity checks pass. E032 is running. E033 bounded nonlinear
OOF stacking completed938/1066, below E028958, and passed fresh-output verification.
Prepare sequential E034 manifold mixup from the independent frozen control (D-E033)
after E032, unless E032 already reaches the verified92% target. Do not overlap
large fits in limited physical memory. Keep E023 paused. E034 is unmeasured.

Conditional fallback D-E034: E035 fresh earlier-boundary caches, then E036 deeper
mixup, unfreezing last6 stage2 blocks in the same existing ConvNeXt. Execute only
if E032/E034 finish below verified981/1066. No new/resumed backbones. This deeper
implementation must pass boundary/gradient/frozen-state and synthetic full-path
checks before scheduling; real results remain unmeasured until execution.

Completed-model diversity: E037 adds the already trained ViT to E028's three
frozen members, with the same fitting-only OOF category-weight rule. Cached
validation: equal962/1066, weighted966/1066; full-image verification is running.
E037 full-image verification subsequently passed:966/1066 is the current best.
E038 is now fitting after that verification:
a joint four-encoder embedding SVM with six fitting-only CV candidates (D-E036).
Both use completed checkpoints; E023 stays paused and the deeper training queue
is unchanged. No test fitting or submission.

E038 fitting-only CV selected C1,no scaling,no class weighting; cached main
validation961/1066 (90.15%), below E037966. Image verification is running and
will preserve source-bound fresh pooled features. E039 is queued afterward:
one fixed shrinkage LDA on all3840 frozen embedding coordinates, fitting only
training rows and verifying the reloaded head on those hashed fresh image
features. No parameter sweep, no new/resumed backbones (D-E037).

E032 completed20epochs, retained epoch0:951center/950TTA/959fixedblend, all
fresh-image checks pass; no augmentation training gain. E034 is now running from
the independently reproduced frozen control947 with manifold mixup. E023 remains
paused. E037966 stays best; goal981notreached. E039 remains queued behind E038.

Subsequent completion: E038 verified961/1066, E039 verified943/1066; neither beats
E037966. E034 mixup is running. E040 is ready for execution after63 checks and
actual four-policy crop-shape preflight: three fixed long-axis crop positions on
the completed E037 models, immutable category weights, hashed fresh-center reuse
and actual additional image views. Exact crop_pct1 square views reuse identical
center outputs; ViT crop_pct.9 still computes them. See D-E038 and the fitting-only
context audit. No new/resumed backbones; target981stillunmet.

E040 is running from committed175a986 while E034 continues. E041/E042 are now
predeclared (D-E039): low-capacity fitting-OOF temperature/global confidence
calibration, followed conditionally by the same calibrated policies on three
context views. No new images/encoders or validation fitting. Both variants and
their fixed context combinations are defined before either outcome.66 checks
pass, including fold-leakage guards and synthetic fit/export/image-prediction
paths. New calibration gains remain unmeasured; E037966 stays best.

E041 subsequently completed/verified:962temperature-only/965temperature+global,
both below E037966. Parameters immutable; E042 is queued behind actual E040 view
completion, with no refitting. E034/E040 are the active CPU jobs; deeper E035/E036
remain conditional. All66 checks pass. Still need981correct for92%.

Restart recovery D-E040: original E034/E040 interrupted by Windows boot04:52:51.
E043 reuses the hash-pinned complete low crop and recomputes high; E044 verifies
the saved epoch10 mixup checkpoint from17 completed epochs. E042 consumes E043
with unchanged rules. E035/E036 remain conditional; E023 is stopped and must not
be relaunched. D-E041 prepares E045/E046, a targeted official384 initialization
of the same ConvNeXt-Base architecture plus six-setting fitting-CV linear SVM,
only after recovery below target. No bigger model or remaining-screen restart.
All new source/model gains remain unmeasured until actual runs and image checks.

E044 recovery verified953center/952TTA/962fixedblend after17 completed source epochs. E037966 remains best; E043 active and deeper/384 follow-ups conditional.

2026-12-04 USER STOP supersedes all prior queues/resume plans: export best E037966/1066 as S004, then stop. E043 weighted tied966, E042 failed on stale reference path with no score. Deeper and384 follow-ups cancelled unstarted; original outstanding backbone screen remains stopped. No automatic resumption.92% target not reached.

S004 completed/validated1340 submission rows from E037 weighted. No new score/training/upload. STOP remains in force; no pending experiment queue.

December4 follow-up: Spencer reports89.8% test accuracy for E037, separately
from90.62% verified local validation. See [the next-steps handoff](../docs/NEXT_STEPS.md)
for the cancelled plans, proposed priority order, evaluation safeguards and
restart conditions. This is documentation only; STOP remains in force and no
experiment queue has been reactivated.

December4 explicit resume: Spencer says Follow the document and continue.
D-R001 supersedes the stop for the documented current-model candidates only.
E045/E046/E047 notes reauthorized; E045 head then E046 six-setting fitting-CV
SVM run sequentially with actual-image checks. Six matching E024 CV baseline
rows and exact shared folds/feature hashes verified before execution. E047
depends on fitting evidence; deeper training/calibration retry remain later
conditional work. E023 stays stopped and BEiT deferred. Test89.8% is external
feedback, not a tuning input. No new gains measured yet.

Independent optional E048 calibrated-context retry completed while E045 extracts
features:966temperature-only/964temperature+global, verified with zero difference
on source-bound actual-image outputs. No improvement over E037; calibration
retry is finished. Continue the384 representation/SVM sequence.

E045 completed and verified950/1066 at epoch23, frozen encoder unchanged and
all fresh-image labels match. Current ensemble966 remains best. E046 fitting-CV
SVM is running on the completed384 feature cache, using the same six candidates
and exact folds established before execution. No test-score claim.

E046 subsequently verified955/1066 with exact probability/label reload parity.
Matched fitting CV improves3776->3796/4261; all six converge, selectedC1 with
standardization/L2. E047 is now fitting the unchanged five-member category
ensemble to assess complementary errors. Existing E037966 remains the best.

E047 completed/verified968equal/967weighted. Equal voting is the new local best
by2 over E037966, below981; no test score is available for it. Following an
automatic-review block, Spencer explicitly approved E035/E036 again. E035 is
now generating the earlier-prefix caches; E036 waits for current deployment/
restart preflight. Its fixed50/50 reference is now the pinned E047 equal968,
chosen before deeper training. E023 stays stopped; BEiT stays deferred.

D-R004 completed: E035 cache89.79min, E036 all20 epochs selected raw epoch20. Verified center/TTA958/1066 (89.87%), fixed E047-equal blend968/1066 (90.81%), tied baseline; all fresh-image label and source/frozen-state guards pass. Target981 missed. Keep simpler E047 equal; S005 export is the sole active handoff step (D-S005). E023/BEiT stay stopped. All-labeled-data refit was discussed as an unmeasured future proposal only, not authorized/queued; main split remains unchanged.

D-S005 completed: submissions/final/E047_equal_S005.csv contains1340 unique sample-ordered id,label rows; all1364 model/source/data/image inputs unchanged, S003/S004 preserved. SHA256 0fef62b74726cacdec9288635d30020b64306d05a0a3ac8911842a47e6534712. No fitting, new validation measurement or upload. All documented work is complete; no further experiment queued. Test accuracy unknown.

D-F001 authorized by Spencer after reported S005 test90.796%: F001 refit existing E047 equal classifiers on all5327 labeled rows with settings frozen; S006 separate CSV. Original split unchanged for historical comparisons, no independent full-fit validation score. Same branch explicitly requested; no outstanding architecture resumes.

D-F001 completed: F001 refit all5 on5327 labeled rows; S006 export interrupted externally and retained failed; S007 recovery completed new1340-row CSV E047_fullfit_S007.csv with source/hash/sample-order/equal-vote checks. S005 unchanged;22 predictions differ. No new validation/test accuracy. No further work queued.

E049 completed. The MLP scored 89.31% against 89.59% for the matched linear head and 90.81% for E047. The promotion gate failed.

E050 completed. Bookstore/library top-two specialist scored 969/1,066 versus E047's 968, with a two-image loss across fitting folds. Keep the existing submission.

D-E051 started for the 95% official test accuracy goal. Screen pinned ConvNeXt V2 Large with the 288-pixel policy on the committed split. Compare the saved head with E015 and analyze paired errors against E047 before any ensemble change. S007 remains the reported test benchmark at 91.293%.

D-E052 staged while E051 is extracting. A one-run process-exit hook runs fixed E052 and E053 sequentially after E051 success. Exact E047 fitting-fold membership reproduced in preflight. Compare the E052 member and the six-member equal vote, then verify saved-model inference if the predeclared gate passes.

D-E054 runs E054 through E056 after the reported S008 tie with S007 at 91.293%. The pinned ViT Large uses published 224-pixel preprocessing and the fixed five-member comparison replaces the ViT Base member. The process exit hook carries the result without periodic model checks.

E054/E055/E056 completed. Standalone ViT Large did not improve the best members, and the replacement vote tied E047. E057 kept both ViTs and scored 975/1,066, with six additional correct predictions across the fitting folds. It missed the 978 gate. No new final submission was selected.

D-E058 started after the S008 tie. Compare verified Large global features with global-plus-four regions and the matched six-way vote on the original split. The controller writes a single completion record. Promotion requires at least 978 correct validation examples, positive fitting net and two fitting-fold wins.

E058 completed at 972/1,066 for the spatial replacement vote, one below the matched global vote. The promotion gate failed.

D-E059 is running following the actual-image benchmark. The completion hook sequences E059, E060 and E061 and releases its temporary Windows activity request at exit.

E059 through E061 completed at 962, 969 and 979 correct of 1,066. E061 passed the preregistered gate and proceeds to E060 fresh-image verification, F003 final refit and S009 local export.

F003 and S009 completed. The seventh model was fit on all 5,327 labeled images and exported in a verified equal vote. Official test accuracy remains pending.

# Upstream experiment plans

## E016 — augmented ConvNeXt GPU handoff (planned)

Prepare matched head-only versus full encoder adaptation, with a lighter
last-stage option, for a teammate's possible NVIDIA laptop. See D-E016,
configs/convnext_augmented_finetune.yaml, the E016 note and docs/GPU_HANDOFF.md. Only local
smoke/testing is authorized for the current handoff; full results await actual
execution. No accuracy improvement or CUDA verification has yet been measured.


## E017–E019 — local augmented-head and view factorial

Run the fixed original/augmented-head by original/ten-view comparison described
in D-E017-E019 and four pre-run notes. Keep the E016 GPU handoff independent.
Candidate confirmation (if at least +5 correct images) uses predeclared split
seed 1337 with fresh heads and locked epoch counts. No test inference/upload.
