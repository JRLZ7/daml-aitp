# Next steps for improving the scene classifier

Updated December 4, 2026. All modeling experiments in this authorized plan have
completed. The best verified result is E047 equal voting, 968/1,066 (90.81%).
E036's deeper-model blend ties it and requires additional inference passes, so
retain E047. The 92% target was not reached. S005 submission export has passed
all checks: [download the 1,340-row CSV](../submissions/final/E047_equal_S005.csv).
E023 and BEiT remain stopped/deferred; no new experiment is queued.

## Current baseline and the reported test result

E037 combines ConvNeXt features with a linear SVM, EfficientNetV2-M, DeiT III
and ViT. It uses category-specific voting weights learned from fitting-only
out-of-fold predictions. This was the baseline at the previous stop, tied with
the more expensive three-crop variant. The resumed E047 equal ensemble adds
the E046 384-pixel ConvNeXt SVM and is now the best verified local result:
**968/1,066 = 90.81%**, two more correct than E037. Its test accuracy is unknown.

- **Validation:** 966/1,066 = **90.62%**, verified against reloaded image predictions.
- **Test:** **89.8%**, reported by Spencer for this model on December 4. The
  evaluation platform, evaluated subset size and exact submitted-file identity
  have not been independently confirmed.
- **Associated local export:** [E037 S004 CSV](../submissions/final/E037_category_weighted_S004.csv),
  with 1,340 predictions. This row count does not establish the test-score denominator.

Local `data/test.csv` contains only `id,file_path`; `data/train.csv` also contains
`label`. Test accuracy therefore cannot be calculated independently from these
local files. The submission contains model predictions, and the official test
evaluator must compare them with the correct labels. Validation accuracy can
be calculated locally because the committed validation rows have known labels.

The reported test score is about **0.82 percentage points below validation**.
That gap alone does not establish a preprocessing bug or overfitting; sampling
variation, differences between the datasets and repeated validation selection
are possible explanations. We need better evidence before attributing a cause.
If the goal is **92% test accuracy**, the required improvement over 89.8% is
**2.2 percentage points**. Reaching 981/1,066 on local validation would exceed
92% there, but would not establish 92% on the test set.

Sources: [E037 comparison](../experiments/metrics/E037-four-model-category-v1/comparison.json),
[S004 export checks](../experiments/metrics/S004-E037-category-submission-v1/verification.json),
[reported test result](../experiments/metrics/S004-E037-category-submission-v1/reported_test_result.json).

## What was planned before stopping

These were prepared follow-ups, not completed experiments or measured gains.
The deeper-training and higher-resolution paths had separate conditional queues.

| Work | Reserved experiments | Purpose | Current status |
| --- | --- | --- | --- |
| Earlier ConvNeXt activation caches | E035 | Allow more encoder layers to train | Completed in 89.79 minutes; all seven views and cache checks pass |
| Deeper ConvNeXt fine-tuning | E036 | Adapt the last six stage-2 blocks, stage 3 and scene head | Verified: 89.87% center/TTA; 90.81% fixed blend ties E047 |
| Official 384-pixel ConvNeXt-Base initialization | E045 | Improve spatial features with the same architecture | Verified: 950/1,066 = 89.12%; not a new best |
| Linear SVM on the new features | E046 | Select regularization and scaling using fitting-only CV | Verified: 955/1,066 = 89.59%; matched fitting CV improves by 20 correct |
| Five-model category-weighted ensemble | E047 | Add the new SVM to E037's four members | Verified: 90.81% equal / 90.71% weighted; new local best by 2 examples |
| Calibrated three-crop combination | E042; retry E048 | Combine existing confidence calibration and crop views | Retry completed: 90.62%/90.43% validation; no improvement |

The outstanding E023 architecture screen remains stopped, and BEiT remains
deferred. Neither is part of this proposed continuation.

## Execution order

### 1. Strengthen the comparison process

Keep the committed fitting/validation IDs, shared `src.dataset` loader and
`classes.csv` order. Preserve the current E037 checkpoint, weights and S004 CSV.
Specify a small candidate set and selection rules before further validation
inspection. Compare fitting-only CV performance and error diversity before
spending more CPU on candidates.

Our existing out-of-fold results are conditional on previous model and
hyperparameter choices; they are not a fresh independent estimate. For an
unbiased outer-fold assessment of an encoder that learns scene labels, that
encoder must also be trained inside each outer fitting fold. Account for that
CPU cost, or explicitly label a cheaper analysis as conditional. Fit scaling,
calibration and ensemble weights only on fitting data. Use external test scores
sparingly for final assessment rather than weight or hyperparameter tuning.

### 2. Try the higher-resolution ConvNeXt features, then their SVM

I would now prioritize this path before another long fine-tuning run: previous
head/weight changes produced small gains, so stronger features are a more useful
next hypothesis. This is a proposed priority change, not a measured advantage.

Use the official `convnext_base.fb_in22k_ft_in1k_384` checkpoint. Its audited
source lists ImageNet-22k pretraining and ImageNet-1k fine-tuning. It has the same
ConvNeXt-Base architecture as our current model, with different initialization
and published 384-pixel squash preprocessing. This is more than resizing the
existing checkpoint. Verify the pinned revision and weights hash before use.

First extract frozen fitting/validation features and train the configured
30-epoch linear head. Then search six linear-SVM settings: C in {0.1, 1, 10},
with either no additional scaling or standardization followed by L2 normalization,
and no class weighting. Select SVM settings using three fitting folds.

References: [frozen-head config](../configs/convnext384_frozen.yaml),
[SVM config](../configs/convnext384_svm.yaml),
[source audit](../experiments/metrics/E045-convnext384-frozen-v1/pre_run_source_audit.json).
Completed: frozen feature extraction took 4,027.94 seconds and head fitting
1.39 seconds. The head scored 950/1,066, and the selected SVM scored 955/1,066.
The SVM improved the six-candidate matched fitting CV from 3,776 to 3,796 correct
out of 4,261. These are conditional selection results, not nested CV estimates.
CPU-only execution remains the constraint.

### 3. Test the five-model ensemble

If the new representation provides useful fitting-fold accuracy or complementary
errors, compare the predeclared equal and category-weighted five-model ensembles.
A member need not beat the ensemble individually to help it. Keep the existing
reliability rule and its smoothing settings; do not search validation weights.
The saved SVM recipe must be refitted within each outer fitting fold with fresh
calibration indices local to that fold.

Use [the five-model config](../configs/five_model_category.yaml). Verify the exact
deployment rule and all member hashes. Previously image-verified outputs can be
reused only with matching checkpoints, rows, classes and complete provenance.
Retain E037 if the candidate regresses.

### 4. Consider deeper fine-tuning if features and voting still plateau

The prepared [deeper config](../configs/deeper_mixup.yaml) trains the last six
stage-2 blocks, stage 3 and head of the existing ConvNeXt from our independently
trained frozen control. It requires new activation caches; the old final-stage
caches cannot support those earlier gradients.

The recipe uses five fitting views, mixup alpha 0.4, EMA 0.999 and at most
20 epochs on CPU4. Learning rates are 5e-6 for the stage-2 suffix, 1e-5 for stage 3
and 1e-4 for the head. Preserve epoch zero and verify center/flip inference and
the predeclared blend. Budget roughly 15.5 GB for the new caches; real runtime
is unmeasured. The D-R002 restart prerequisite is now implemented: future runs
save an atomic epoch bundle with raw weights, optimizer, scheduler, EMA, random
states, history and coherent selected-checkpoint bytes. Synthetic interrupted
and uninterrupted training match. The actual cache finished in 89.79 minutes;
source-hashed readiness passed and E036 completed all 20 epochs. All 71 required model checks passed; the
full 72-test suite also includes one failing notebook artifact check caused by
independently modified notebooks with saved outputs, which were preserved.
The fixed 50/50 blend now references the verified E047 equal
ensemble (968/1,066), selected before deeper training in D-R004, rather than the
older E028 ensemble. No blend-weight search is introduced.
See [restart instructions](../README.md#epoch-restart-state-for-future-augmented-fine-tuning).

This had lower priority because the completed final-stage mixup recovery reached
89.40% alone and 90.24% in its fixed blend, below E037.

Measured E036 outcome: selected raw weights at epoch 20 score 958/1,066 (89.87%)
for both center and center/flip averaging. The fixed blend scores 968/1,066, tying
E047 after correcting 17 and regressing 17 predictions. All three actual-image
label checks pass, with maximum probability difference below 6e-7. The unchanged
frozen state and source-input checks pass. Recorded runtime is 602.71 wall minutes,
including verification and several Windows standby periods; this is not
continuous compute time. Keep the simpler E047 equal ensemble. See the
[E036 report](../experiments/metrics/E036-deeper-mixup-v1/metrics.json).

### 5. Keep the failed calibration retry as a low-cost optional check

E042 failed because `reference_predictions` still referenced incomplete E040
outputs. A future retry needs a new run ID and both reference fields corrected
to the completed E043 weighted result in
[the recovery config](../configs/calibrated_context_recovery.yaml).
This optional check has now completed as E048 using
[the corrected configuration](../configs/calibrated_context_retry.yaml),
independently alongside feature extraction. Temperature-only scored966/1066
(90.62%), while temperature+global scored964/1066 (90.43%). Both verified with
zero probability difference on the source-bound actual-image outputs. It did
not improve E037; retain the original failed E042 record and schedule no further
calibration search from these results.

## Conditions for continuing

Spencer's subsequent instruction to follow the document supersedes the stop
for this plan. E045/E046/E047 notes have been reauthorized without reusing any
completed/failed run ID. Their comparison uses the six matching E024 fitting-CV
rows after checking exact fold IDs and original feature hashes. E045 extraction
and image checks use CPU4,batch4 while running one heavy process at a time;
SVM fitting remains CPU2. See D-R001 in [the decision log](DECISIONS.md).
Inspect existing outputs and update run notes and dependent paths before later
stages. E042's failed ID must not be reused. The updated384 controller has finished.
The approved deeper controller has also finished; historical recovery controllers
retain obsolete references and must not be relaunched. S005 export is complete;
no experiment or export work is queued.

Record failed and negative results, verify saved-model inference, and export a
new submission under a new filename only after selecting a candidate. No
unmeasured method is promised to reach 92%. Spencer supplied the test-score
feedback; Codex prepared this handoff and recorded it. The completed measurements
above do not establish 92% accuracy.

## Discussed future option, outside this completed modeling plan

After freezing the final recipe, a separate final submission refit could use all
5,327 labeled training images, including the 1,066 previously held out. This would
add 25% more fitting examples, but its benefit is unmeasured. Frozen features could
be reused to refit the SVMs and heads. A fitting-only learning curve could first
assess the value of additional examples. This is a proposal only: neither work
has started or been queued. It would require a separate documented final-fit
protocol and new run IDs. Keep the committed split and original models for all
main comparisons; after an all-labeled-data refit, the old holdout accuracy would
be a training score, not a valid validation measurement. No test labels are used.

## Authorized full-data follow-up completed

Spencer subsequently authorized the proposed all-labeled refit and requested the same branch. F001-E047-all-labeled-v1 refitted the fixed five classifiers on all5,327 labeled images; exact original encoders and equal voting retained. Fixed neural epochs18/18/25, original selected SVMs with local3fold calibration. No test labels and no independent validation score. S006 inference was externally interrupted after two members; preserved failed. S007 recovered only checked features and completed all predictions.

New [full-fit submission CSV](../submissions/final/E047_fullfit_S007.csv):1,340 verified rows, SHA256409382ea976c535c9425a8c3ff62d032ea76e111dbdd39d7bbf106e9644ea6b0. S005 is byte-identical;22 predictions differ. The user-reported S005 test accuracy is90.796%; S007 test accuracy is unknown. [Verification](../experiments/metrics/S007-E047-fullfit-recovery-v1/verification.json). All authorized jobs finished, none queued. Nonlinear feature classifiers/error audits/stronger encoders were discussed as future options only, not executed.
