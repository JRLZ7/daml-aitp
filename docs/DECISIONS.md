# Decision log

Record important choices here when making them, rather than reconstructing the
story before presenting. Distinguish observations, hypotheses, and measured
results. These entries were drafted with Codex; team members should review them.

For each new decision record: date, status, problem, choice, alternatives,
reasoning, evidence/artifacts, tradeoffs, and what would make us reconsider.
Add an experiment ID when performance is involved. Keep earlier entries and
append a dated update when a choice changes.

## D001 — Shared Python environment

- Date: 2026-11-21. Status: implemented.
- Choice: Python 3.11; initial machine uses 3.11.9. Record exact installed packages
  in `requirements-macos-py311.lock.txt`.
- Why: a tested shared environment makes setup and reproducing issues easier.
  This is a coordination choice, not a claim that 3.11 trains better than 3.13.
- Alternative: separate Python versions for each teammate.
- Evidence: dependency checks and a 67-class ResNet-18 CPU forward pass passed
  during setup. This checked installation, not model accuracy. Apple MPS was
  detected outside the execution sandbox; GPU training has not yet been tested.
- Tradeoff: the Mac lock file is not a guarantee of portability to CUDA/Linux.
  Record the actual environment used for each training run.
- Revisit if: the selected training platform requires a different supported version.

## D002 — Keep data and large artifacts outside Git

- Date: 2026-11-21. Status: implemented.
- Choice: download course data independently into ignored `data/raw/`; ignore
  credentials, environments, weights, and temporary outputs. Track code, configs,
  split IDs, compact results, and selected final prediction CSVs.
- Why: avoid distributing restricted images or credentials and keep the repo usable.
- Alternative: store all artifacts inside the source repository.
- Evidence: `.gitignore`, `data/README.md`; ignore rules were checked against
  representative data, credentials, and retained result paths.
- Tradeoff: final weights need an instructor-accessible location and checksum.
- Revisit if: a team-only artifact store is needed; preserve course restrictions.

## D003 — One fixed stratified validation split

- Date: 2026-11-21. Status: implemented.
- Choice: sort labeled training records by ID and make an 80/20 stratified split
  with seed 42. Reuse saved IDs for the main experiment comparisons.
- Why: preserve class representation and compare models on the same images.
- Alternatives: different random splits per run; full cross-validation initially.
- Evidence: `splits/metadata.json`, `splits/class_counts.csv`, and
  `scripts/prepare_data.py`. There are 4,261 fitting and 1,066 validation images;
  every class has 15–17 validation images. A separate rerun reproduced the files.
- Tradeoff: a single small validation set is noisy and can be overfit through
  repeated selection. Row stratification does not establish that visually
  similar images are absent across the split.
- Revisit if: a training-only similarity audit reveals related examples across
  the split, or finalist comparisons are unstable. Document any replacement
  split and rerun all compared baselines on it.

## D004 — Validate inputs before fitting

- Date: 2026-11-21. Status: implemented.
- Choice: check manifest schemas, counts, labels, ID/path uniqueness, split
  separation, sample/test IDs, and image decoding; record manifest hashes.
- Why: data and path errors can invalidate experiments before modeling starts.
- Alternative: discover input problems during training.
- Evidence: all 6,667 provided images passed verification and RGB decoding.
- Limits: CSV hashes do not hash image bytes. Path checks and decoding are not a
  perceptual-duplicate audit. Test image decoding supplies no labels and does not
  fit a model. Do not inspect test images to manually assign labels.
- Revisit if: course files change or new input failures appear.

## D005 — Frozen features first, then fine-tuning

- Date: 2026-11-21. Status: proposed; no training results yet.
- Choice: begin with an explicitly identified ImageNet-only ResNet-50 checkpoint
  and a trained 67-class linear head. Then compare fine-tuning and ConvNeXt-Tiny.
- Why: separate pipeline correctness and pretrained feature quality from gains
  due to adapting the encoder or changing architecture.
- Alternatives: train from scratch; start immediately with a large ensemble.
- Evidence needed: baseline validation predictions, accuracy, runtime, and
  checkpoint provenance. `config.yaml` currently says ResNet-18 as scaffolding;
  it does not establish the final baseline architecture.
- Tradeoff: the first baseline may not maximize accuracy; it creates a reference.
  Verify the exact checkpoint training data before downloading/using weights.
- Revisit if: available compute makes ResNet-50 impractical or measured results
  favor another architecture. Architecture names alone do not establish compliance.

## D006 — Select by validation accuracy and retain individual predictions

- Date: 2026-11-21. Status: planned.
- Choice: primary metric is overall accuracy. Also save per-image probabilities,
  true labels, class order, and confusion/per-class summaries on validation only.
- Why: match scoring while identifying failure modes and comparing ensembles on
  identical examples. Small per-class samples need cautious interpretation.
- Alternatives: choose by training loss, macro accuracy, or public leaderboard.
- Initial loss proposal: ordinary cross-entropy without class reweighting; observed
  class counts range only from 76 to 83. Test changes rather than assuming them.
- Evidence needed: run artifacts linked from `experiments/results.csv`.
- Tradeoff: repeatedly tuning on one validation set can still overfit it. Confirm
  finalists using a planned second split or a small cross-validation comparison.
- Revisit if: substantial preprocessing failures or class imbalance are discovered.

## D007 — Test scene context before adding architectural complexity

- Date: 2026-11-21. Status: hypothesis to test.
- Choice: compare whole-room context, gentler crops, resolution, and eventually a
  whole-image plus local-view representation using permitted ImageNet features.
- Why: hypothesize that some classes need layout while others need object detail.
  Aggressive crops could remove useful evidence; this has not been measured here.
- Alternatives: default augmentations throughout; add larger models immediately.
- Evidence needed: controlled experiments and validation-only error analysis in
  `experiments/PLAN.md`. Multi-scale literature motivates a question, not a claim
  that this team will obtain the published gains.
- Tradeoff: extra views cost inference time and can overfit a small validation set.
- Revisit if: crops/resolution fail to improve repeatable validation performance.

## D008 — Prefer tested gains and complementary errors

- Date: 2026-11-21. Status: planned.
- Choice: allocate runs to explicit hypotheses; confirm promising changes;
  ensemble models only when saved validation predictions demonstrate a gain.
- Why: improve learning per experiment and avoid spending the deadline on an
  unmanageable search. A different architecture may still make the same errors.
- Alternatives: many untracked trials; select by tiny score changes or leaderboard.
- Evidence needed: paired predictions, number of corrected/regressed examples,
  run seeds, training time, and finalist confirmation.
- Tradeoff: fewer architectures are explored. No method guarantees competition rank.
- Revisit if: new evidence identifies a stronger failure mode worth investigating.

## D009 — E001 frozen-feature training recipe

- Date: 2026-11-21. Status: selected for implementation; E001-seed42-v1 pending.
- Choice: explicit `ResNet50_Weights.IMAGENET1K_V2` from ImageNet-1K. Use its
  deterministic resize-232/center-crop-224 normalization for fitting and validation.
  Extract frozen 2048-dimensional features once, keeping all encoder layers and
  BatchNorm in evaluation mode; fit a linear 67-class head on CPU.
- Why: a small, inexpensive run isolates how useful pretrained features are and
  provides cached features for later head-only comparisons. No random augmentation
  means one cached feature vector represents exactly one specified image view.
- Head recipe: 30 epochs, AdamW, learning rate 0.001, weight decay 0.0001,
  batch size 128, cross-entropy, seed 42. Select best validation accuracy and keep
  the earliest epoch on ties. These are initial settings, not tuned optima.
- Alternatives: image augmentation per epoch, fully fine-tuned encoder, sklearn
  logistic regression, or an expensive head hyperparameter search immediately.
- Tradeoff: deterministic center crops can discard room edges; caching prevents
  fresh augmentation, and a simple optimization recipe may leave head performance
  untapped. CPU head training and accelerator feature extraction can yield small
  numerical differences across hardware. Save actual versions/device and predictions.
- Evidence needed: unchanged encoder tensors, validation metrics and probabilities,
  learning curves, source checksum, and a checkpoint reload evaluation.
- Config: `configs/baseline.yaml` is authoritative for E001. Root `config.yaml`
  remains the split-preparation config; its old model/training fields are unused
  scaffolding, not baseline settings. Avoid regenerating split metadata to change
  model hyperparameters.
- Source: [official ResNet-50 weights and transforms](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html).
- Revisit after: baseline errors/curves identify optimization, context, or encoder
  limitations. Record measured outcomes in `experiments/notes/E001-seed42-v1.md`.

## 2026-11-21 outcome update — D005, D006, D009 / E001-seed42-v1

- Status: implemented and measured; supersedes initial proposed/planned statuses
  for the frozen baseline and validation-artifact recording above.
- Selected frozen ResNet-50 baseline reached 829/1,066 (77.7674%) local validation
  accuracy at epoch 30 of the 30 predeclared epochs. Fitting accuracy was 99.7888%.
- Reloaded full checkpoint reproduced all validation predictions on MPS; 318
  encoder tensors remained identical to the official ImageNet source. Five
  pipeline checks passed. See the run note and compact metrics for checksums.
- Decision: retain this run as the E001 reference. Best epoch is at the training
  boundary, so do not claim convergence. No change to split, training duration,
  or preprocessing was made in response to intermediate results.
- Interpretation: the fitting/validation gap motivates testing generalization
  and input context; it does not establish which change will improve accuracy.
  Confusion pairs are small-sample observations, not explanations by themselves.
- Next evidence: validation-error review and separate fine-tuning/context
  comparisons. No test predictions or Kaggle uploads were made for this run.

## D010 — Remove unused scaffolding after the first working baseline

- Date: 2026-11-21. Status: implemented at user request.
- Choice: remove the three empty notebooks and redundant directory placeholders;
  keep the working Python package and `src/__init__.py`. Remove notebook-only
  direct dependencies from minimal requirements; preserve the original environment
  lock file and all historical run records. No installed packages are uninstalled.
- Simplify root `config.yaml` to the class count, seed, and validation fraction
  actually consumed by preparation. Training uses `configs/baseline.yaml`.
- Why: show only usable functionality and eliminate misleading ResNet-18 settings
  and notebook commands. Add notebooks later when they contain actual analysis.
- Provenance: keep the existing split metadata and checkpoint intact. Data
  preparation preserves creation-time metadata when the full recomputed report
  differs only in the hash of unused config text. All other differences and
  changed split-file content still trigger review rather than replacement.
- Alternative: leave empty future-work files or rewrite historical metadata.
- Validation: re-run preparation and check all saved split files stay byte-identical;
  run pipeline checks. The original baseline config remains in Git history.
- Revisit if: a working notebook or additional artifact storage is implemented.

## D011 — Four-candidate regularization suite on cached E001 features

- Date: 2026-11-21. Status: predeclared for execution; E009-regularization-v1.
- Choice: four independent multinomial L2 logistic-regression fits with
  C=[0.01, 0.1, 1.0, 10.0], lbfgs, tol=1e-4, max_iter=1000, seed 42.
  Fit only the fitting split; use unchanged raw E001 features and class order.
- Why: test the inexpensive head-fitting explanation for the gap before changing
  image preprocessing or the encoder. Smaller C increases L2 regularization.
- Alternative: an AdamW weight-decay grid, broader automated search, or immediate
  fine-tuning. C isolates regularization within this suite; comparing with E001
  also changes optimization/convergence and cannot isolate regularization alone.
- Evidence: verify cached ID/label alignment and source hashes, save every
  candidate's probabilities, convergence, losses, accuracy, timing, and paired
  corrections/regressions. Export full PyTorch checkpoints; re-evaluate the selected
  candidate from actual images with the existing evaluator.
- Selection: converged candidates only; highest validation accuracy, then lower
  log loss, then smaller C. Four candidates fixed before running; no grid expansion
  based on results. Pairwise bootstrap intervals are descriptive, not corrected
  for selection. Additional split confirmation remains necessary for finalists.
- Tradeoffs: raw feature scales affect regularization; no standardization is
  introduced here. The selected score reuses validation and may be optimistic.
- Config/note: `configs/regularization.yaml`,
  `experiments/notes/E009-regularization-v1.md`. No test inference or Kaggle uploads.
- Implementation dependency: declare threadpoolctl directly to bound BLAS threads;
  it is already present in the saved environment. No new package install is needed.
- Revisit: after all four outcomes, decide whether to retain a head candidate
  and move to validation-error review/context/fine-tuning experiments.

## 2026-11-21 outcome update — D011 / E009-regularization-v1

- Status: completed. All four predeclared L2 fits converged with no warnings.
  Validation accuracy for C=[0.01,0.1,1,10] was [75.42%,77.58%,76.64%,76.17%].
- Decision: keep E001's 77.77% as the current reference. C=0.1 is selected within
  this suite only; it corrected 38 baseline errors and regressed on 40 (-2 net).
- Interpretation: a smaller fitting/validation gap does not guarantee higher
  validation accuracy. This grid found no improvement; it does not rule out all
  regularization methods or establish an independent estimate of relative quality.
- Evidence: all four checkpoint hashes and cached predictions checked; encoders
  identical to E001. Full-image MPS reload of C=0.1 reproduced all validation
  labels. Nine pipeline checks pass. Run note/compact summary retain the details.
- Next: validation-error review followed by a controlled scene-context experiment;
  fine-tuning is still separate. No post-hoc grid expansion or ensemble tuning,
  test inference, or Kaggle submission occurred.

## D012 — Integrate Spencer's analysis and classical baseline with the shared pipeline

- Date: 2026-11-21. Status: implementation selected; verification pending.
- Sources: Jason 6edbfc2, Spencer 859926a. Preserve both histories with a normal
  merge on `codex/integrate-team-workflow`; do not rewrite the original branches.
- Keep Jason's manifest/split loader, neural pipeline, tests, and historical
  results. Keep Spencer's populated notebooks and classical RGB/histogram + SVM
  method. Preserve his original CSVs unchanged in a named archive.
- Resolve the dataset conflict by using the existing shared loader, canonical
  column names, data/raw layout, and classes.csv order. Adapt notebook calls
  instead of carrying duplicate loaders or independently generated splits.
- Reason: one data contract prevents silent divergence and retains useful work
  from both branches. All 1,066 validation IDs and true labels were explicitly
  checked to match before comparing the recorded classical and neural scores.
- Factor classical feature/fitting code into src.classical; notebooks call it.
  Preserve the fixed recipe and record the E010 integration rerun separately.
- Clear current notebook outputs and keep galleries local. Do not restore empty
  future-work notebooks. Optional Jupyter requirements remain separate from core.
- Alternatives: choose one branch wholesale, blindly accept ours/theirs, or keep
  parallel incompatible loaders. Those would discard useful work or create drift.
- User explicitly chose to leave repository visibility unchanged despite existing
  public notebook image history. Clear current outputs without rewriting history.
- Evidence plan: all tests, both notebooks end to end, fixed classical rerun and
  checkpoint reload, unchanged shared split and neural artifacts. See
  docs/INTEGRATION.md and docs/TEAM_WORKFLOW.md for rationale/handoff details.
- Revisit if: integrated notebook/module paths or artifact provenance diverge.

## 2026-11-21 outcome update — D012 / team integration

- Both source histories were merged in cd2ce31. All 12 checks pass; both populated
  notebooks run end to end (15 code cells, five rendered charts). Tracked outputs
  remain empty and original CSVs are preserved byte-for-byte.
- E010 reproduced the original dummy 1.5009% and SVM 8.3490% accuracies. All 1,066
  SVM predictions match Spencer's original records, and saved pipelines reproduce
  after reload. This is a new provenance record, not a replacement of old scores.
- Existing split/neural code/config artifacts are unchanged. Keep the ResNet
  baseline as strongest recorded model and use the common interfaces for future
  independent task branches. See the integration review and shared workflow.

## 2026-11-21 artifact-location update — D012

- Move Spencer's ten historical ResNet18 result CSVs from `experiments/` into
  `experiments/metrics/spencer-original/`, alongside his original classical
  results. Preserve each CSV byte-for-byte; SHA-256 was checked during the move.
- Reason: follow the merged metrics layout and keep historical results together.
  An alternative was placing files directly in `metrics/`; the existing named
  archive preserves attribution and avoids mixing historical runs with shared
  run-ID folders. This is an artifact relocation, not a new experiment or score.
- Update notebook 03/04 CSV readers and writers and the archive documentation.
  Clear generated notebook outputs using the existing repository script.
  Leave the shared `experiments/results.csv` index and original CSV values intact.
- Scope: no model, preprocessing, split, label mapping, or training change.
  Historical notebook shared-loader migration remains separate work; no training
  rerun is claimed. Codex performed the relocation and source/path checks.
- Revisit if these historical experiments are adapted to the shared pipeline;
  record any rerun under a new run ID rather than replacing the archived scores.

## D013 — Prepare a submission from the best locally available checkpoint

- Date: 2026-11-21. Inference run: S001-resnet18-submission-v1; verification pending.
- User requested a Kaggle-ready artifact from the best trained model. The local
  ResNet18 low-learning-rate checkpoint records 68.1989% validation accuracy.
  E001's stronger 77.7674% ResNet50 checkpoint is recorded in team notes but is
  absent from this checkout, so it cannot be used for local inference yet.
- Use the saved ResNet18 checkpoint without fitting, test-time tuning, or
  changing preprocessing/class order. Its ImageNet source is explicitly
  `ResNet18_Weights.IMAGENET1K_V1`. Preserve the original weights file.
- Extend the shared checkpoint loader to understand the historical ResNet18
  format, retaining existing ResNet50 behavior and the shared SceneDataset.
  Validate the historical class mapping and saved preprocessing metadata.
- Use the local dataset via `--data-dir data`; the canonical default remains
  `data/raw`. Match the supplied sample submission's IDs, row order and columns.
- Alternative: wait for the remote E001 checkpoint. Produce the best available
  local artifact now and clearly distinguish its score from the team's best
  recorded result. No Kaggle upload is authorized or performed in this task.
- Evidence plan: checkpoint-loading regression tests, full-image test inference,
  unique complete sample IDs, valid labels, finite probabilities, and artifact
  hashes. Record actual execution and AI contributions in the S001 run note.
- Revisit when the E001 checkpoint is available; generate a separate submission
  rather than labeling this ResNet18 artifact as the team's 77.77% model.

### D013 / S001 outcome

- Completed local inference on 2026-11-21: 1,340 valid predictions in exact sample
  order and schema, saved as `submissions/final/resnet18_low_lr_S001.csv`.
  Source checkpoint, CSV, and input hashes are recorded in the S001 note/local
  provenance JSON. No training or Kaggle upload occurred.
- All checkpoint/prediction tests passed, including historical ResNet18 reload
  parity, class-order/preprocessing rejection, and existing ResNet50 inference.
  Full suite: 14 passed; unchanged notebook 03's generated widget outputs fail
  the repository notebook-source check. Keep that unrelated content outside this
  submission-preparation change.
- This is the local 68.1989% model, not the unavailable E001 77.7674% checkpoint.

## D014 — Center-crop control versus whole-room letterbox preprocessing

- Date: 2026-11-21. Status: predeclared for E011; fine-tuning is deferred.
- Compare a rerun of E001 center-crop preprocessing against longest-edge-224 resize
  plus centered padding (RGB 124,116,104). Use PIL bilinear, Python-round dimensions
  (minimum 1), floor left/top padding offsets, and the same ImageNet normalization.
- Keep encoder, split, classes, initialization, head optimizer, learning rate,
  weight decay, batch sizes, 30 epochs, and selection/tie rule identical to E001.
  Use new image features; no augmentation or feature normalization is added.
- Why: test whether the whole-room input policy improves over the center crop.
  Preserving context also changes object scale and adds borders, so this experiment
  cannot isolate a single visual mechanism. Padding can hurt as well as help.
- Evidence: fixed validation-error review, measured crop fractions, paired error
  changes, validation loss/accuracy, encoder equality, and checkpoint reloads.
  The center control must reproduce the old pipeline before interpreting treatment.
- Store explicit preprocessing in new checkpoints and caches. Old checkpoints
  keep their original transforms. Reject unsupported/mismatched specifications;
  evaluation and submission inference must never silently use a different policy.
- Alternatives: stretch images, use multiple crops, increase resolution, or fine-tune.
  Those are separate future experiments, not combined into this comparison.
- Latest main already includes Spencer's separate ResNet-18 experiments. Preserve
  their method and metrics; they are not new work authorized by this E011 task.
- Revisit after the fixed two-run result. Small selected validation gains require
  confirmation; no test inference, Kaggle submission, or further grid tuning here.

- Repository hygiene during this task: newly merged notebooks 03/04 had generated
  outputs despite the existing source-only convention. Preserve local copies and
  clear only outputs/execution counts; retain all source cells and result CSVs.
  Do not rerun those fine-tuning experiments as part of the preprocessing task.

## 2026-11-21 outcome update — D014 / E011 preprocessing

- Center control reproduced all E001 predictions, 30 history rows, and 320 model
  tensors exactly: 829/1,066 (77.7674%), epoch 30, loss 0.797219.
- Whole-image padding reached 823/1,066 (77.2045%), epoch 29, loss 0.816414.
  It corrected 57 baseline errors but regressed on 63; retain the center reference.
- Interpretation: this one padded 224-pixel policy found no measured improvement.
  The six-image difference is small; descriptive paired uncertainty spans zero.
  Context retention, reduced object scale, and padding are intertwined mechanisms.
  Do not conclude that all context-aware preprocessing is ineffective.
- Verification: both encoders unchanged, padded reload reproduces every validation
  label, explicit transform serialization works, and legacy checkpoints retain
  their original transform. Sixteen tests pass. See E011 notes and compact metrics.
- No new fine-tuning, test inference, leaderboard submission, or post-hoc grid
  expansion. Those broader tasks remain future work. Existing Spencer source
  cells/results were preserved; only generated notebook outputs were cleared.

### E011 decision-ID reconciliation after main synchronization

Main independently assigned D013 to Spencer's S001 checkpoint/submission work
while E011 was running on its task branch. The shared identifier for E011 is
now **D014**. Raw E011 run rows and resolved artifacts retain their original
branch-local D013 and source commit a7399a5, rather than rewriting execution
history. In those records, D013 means E011 at that commit; current E011 configs
and notes point to D014. No modeling setting, score, split, or weight changed.
The source commit plus run ID disambiguates historical references.

Preserve main's ResNet18 loader, submission validation, archive relocation, tests,
and original notes. The ResNet50 route additionally uses the saved preprocessing
specification. Historical ResNet18 input handling remains unchanged. Notebook
03/04 retain the latest main's CSV-path edits and source cells; generated outputs
remain cleared. This sync does not train or submit a new model.


## D-E013 — Screen stronger ImageNet-only frozen backbones

- Date: 2026-11-30. Status: proposed/predeclared; E013-convnext-frozen-v1 and
  E013-deit3-frozen-v1. Jason authorized this screen after the strategy discussion.
- Pin ConvNeXt-Base `convnext_base.fb_in22k_ft_in1k` and DeiT-III Base
  `deit3_base_patch16_384.fb_in22k_ft_in1k` to immutable Hugging Face revisions
  in src/timm_models.py. Published author checkpoints document ImageNet-22k
  pretraining and ImageNet-1k adaptation. No scene-trained checkpoints/data.
- Use timm==1.0.22; hash downloaded safetensors/config/model-card files. Store
  original model config and resolved deterministic evaluation transforms in the
  saved checkpoint. Reload must work without external downloads and reject
  source/transform mismatch. Preserve all existing ResNet18/50 interfaces.
- Fully freeze encoders; use the existing E001 30-epoch AdamW linear-head recipe,
  committed split, seed42, and class order. Use published test transforms via
  use_test_size=True. This tests complete pretrained setups, including different
  pretraining and resolution, not isolated architecture causality. No gain promised.
- Why: feature quality is a larger unanswered question than additional head tuning.
  Alternatives: larger ConvNeXt, full fine-tuning, augmentation, resolution sweep,
  ensemble. Defer until this bounded pair is measured. Start ConvNeXt then DeiT;
  do not skip the second because of the first score. No test inference/upload.
- Evidence: unchanged encoder digests, full-image reload parity, saved predictions,
  paired error differences and per-class accuracy. Confirmation on another split
  must fit a fresh head using only that split's fitting IDs. Revisit after both runs.
- Branch scope: start from reviewed origin/main; E012 remains on its separate PR
  and local ignored outputs. Do not silently merge that independent PR here.


### D-E013 interim result — ConvNeXt

- ConvNeXt completed at 947/1066 (88.84%), epoch 9, versus E001 829/1066.
  Corrected 158/regressed 40; keep as a strong candidate and finish planned DeiT.
- Unchanged encoder digest and full-image saved-checkpoint validation verified.
  See the run note/compact evidence. This does not establish Kaggle accuracy.
- Add positive --batch-size options to shared evaluate/predict (default 32) so
  larger 384-pixel backbones can use smaller batches without changing the model.
  No test inference is bundled into this experiment.


### D-E013 completed screen — 2026-11-30

- ConvNeXt: 947/1066 (88.84%), best epoch 9; DeiT: 924/1066 (86.68%), best epoch 18.
  Both used the fixed E001 head recipe and committed split. Keep ConvNeXt as the
  strongest measured single model; no hyperparameter/epoch extension was made.
- Both encoders remain unchanged; each standalone checkpoint reproduces all 1,066
  validation labels after full-image reload. Unit/source suite: 21 passing tests
  on this branch (E012 remains a separate PR with its additional tests).
- DeiT corrects 46 ConvNeXt errors but regresses 69. Test an equal-weight ensemble
  only in a new declared experiment; differing errors alone do not guarantee gain.
- Compare complete pretrained setups, not isolated architecture effects. Shared
  validation has been reused for selection; confirm finalists with fresh heads
  fitted only on the confirmation split's fitting IDs. This is not independent
  final-test evaluation. No test inference/Kaggle upload was performed.
- Run notes and experiments/metrics/E013-backbones-v1 hold exact source hashes,
  environments, timing, paired comparisons and verification. Full weights and
  probabilities remain ignored locally; share within the team when needed.


## D-S002 — Archive the selected ConvNeXt submission candidate

- Date: 2026-11-30. Jason chose E013 ConvNeXt for Kaggle submission and requested
  a GitHub push. Generate predictions from the verified existing checkpoint,
  without retraining or choosing settings from test images.
- Preserve the generated CSV byte-for-byte under submissions/final/ with its
  source commit, weights/CSV checksums, exact inference command and manifest
  hashes. Keep previous submissions and training records unchanged.
- S002 is an inference artifact, not another training experiment or a new
  accuracy measurement. Kaggle upload ID/timestamp/score remain unknown until
  supplied; archive location does not imply final leaderboard selection.
- Weights remain ignored locally; the final code package still needs an
  instructor-accessible copy/link. See the S002 note and metadata for provenance.

## D-E014 / D-E015 — Ensemble and independently initialized final-stage adaptation

- Date: 2026-12-03. Status: proposed/predeclared; no improvement measured yet.
  Runs: E014-equal-ensemble-v1, E015-convnext-independent-v1 and its -control.
- User authorized implementation and execution without Jason's scene checkpoints.
  Best recorded reference remains E013 ConvNeXt 947/1066 (88.8368%). DeiT fixes
  46 ConvNeXt errors but regresses 69. Test equal probability averaging first;
  do not infer a gain from disagreement or reconstruct distributions from confidence.
  The compact tracked CSVs lack probabilities; record a failed prerequisite check.
- Independently download the same pinned ImageNet-only ConvNeXt source. Train a
  fresh 30-epoch frozen linear head with the E013 recipe and retain it as a new
  control, then adapt only encoder.stages[3] and the scene head for 10 epochs.
  AdamW: encoder lr1e-5, head lr1e-4, decay0.01, batch8; validation selection
  uses accuracy and earliest ties. These are untested settings, not measured gains.
- Keep deterministic published 288px transforms, seed42, class order and shared
  split. No augmentation or test inference. Cache float32 frozen stem/stages0-2
  outputs on local disk; no stochastic frozen operations. Recompute the trainable
  stage on every update; test logits/gradient equivalence and frozen-state equality.
  This trades roughly 3.5GB disk for CPU time and limits the experiment to fixed views.
- Alternatives: wait for Jason's trained head, full-network fine-tuning, broad
  ensemble weight tuning, or new checkpoints. Independent warmup avoids the
  unavailable head; partial adaptation bounds CPU cost and model search.
- Evidence: E013 compact metrics and the two new pre-run notes/config. Save actual
  environments, failures, full validation probabilities, histories, source hashes,
  standalone checkpoints and full-image reload parity. Compare against both the
  independent frozen control and historical E013; do not assume hardware parity.
- Revisit after the fixed runs. Additional-split confirmation requires fresh heads
  fit only on its fitting IDs. Keep the old submission available. Codex implements
  and executes at Spencer's request; infer no other member contributions.
- Windows execution prerequisite: core.autocrlf converted the two shared split ID
  CSVs from committed LF to CRLF, breaking their recorded hashes before any model
  ran. Enforce LF for these files in .gitattributes and restore their canonical
  bytes. Metadata, ID membership/order and source manifests remain unchanged.
  E014 v1 records this actual failed attempt; v2 retries after newline repair.
- Predeclare E016-local-equal-ensemble-v1 before any E015 scores: evaluate equal
  averaging of the independently trained frozen control and fine-tuned candidate
  regardless of their individual scores. This produces a locally executable
  within-backbone ensemble and does not replace or claim the missing E013 pair.
  Correlated models may not help; retain the fixed weights and report both components.

## D-E017 — Recreate the missing DeiT ensemble component locally

- Date: 2026-12-03. Status: predeclared. Runs: E017-deit3-independent-v1 and
  E014-equal-ensemble-v3. E015's independent frozen control already matches all
  1,066 E013 ConvNeXt labels, but archived DeiT CSVs lack full probabilities.
- Choice: rerun the exact pinned DeiT ImageNet source and fixed E013 frozen-head
  recipe locally, then compute the originally planned 50/50 two-backbone ensemble.
  This fulfills the requested ensemble without needing Jason's scene checkpoint.
  No further architecture, weight or calibration search is introduced.
- Use configs/deit3_local_frozen.yaml, committed split and class order. Two CPU
  threads bound contention with the active four-thread E015 job; other head/model
  settings match E013. Different hardware/library/resource settings may introduce
  rounding differences; measure parity rather than assume it. Reserve unique IDs
  and notes before parallel execution, with distinct output directories.
- Alternatives: remain blocked on absent probabilities or evaluate only the
  separate E016 within-backbone ensemble. Cost is another CPU feature-extraction
  pass; existing ImageNet source/provenance and shared trainer avoid new machinery.
- Evidence to retain: actual environment/source hashes, unchanged-encoder digest,
  full validation distributions, full-image checkpoint reload and paired results.
  Revisit only after this fixed reproduction/ensemble result; no gains assumed.
  Codex runs at Spencer's request; retain original team code/source attribution.

## D-E018 — Reassess a five-point target under a few-hour CPU budget

- Date: 2026-12-03. Status: proposed/profile pending. User clarified CPU-only
  compute and a few available hours. Treat +5% as five percentage points unless
  corrected: 88.8368% -> at least 93.8368%, requiring 1001/1066 correct (54 more).
  Do not promise this roughly 45% error reduction from the present evidence.
- Current partial fixed-view fine-tuning has not beaten the frozen control after
  two completed epochs. This is an interim observation, not the fixed-run outcome.
  A higher-upside full-image recipe would use fresh training augmentation and
  adapt the encoder; CPU cost must be measured before allocating the remaining time.
- E018-cpu-profile-v1 measures full-network 224px training steps using fitting-only
  samples and discards all fitted weights. No validation accuracy is claimed.
  Keep deterministic 288px validation for any later actual training experiment.
  Source model card uses 224px train/288px test; crop scale .7-1.0 preserves more
  scene context than the generic aggressive crop default. Augmentation settings
  are proposals, not evidence of a gain.
- Also prepare feature-level fusion of existing independently extracted backbones
  as a CPU-feasible candidate. It can learn a new joint classifier from richer
  vectors than the two 67-way outputs, but might still fail to improve accuracy.
  Freeze its candidate set and normalization before examining fusion scores.
- Existing runs remain separate; preserve outcomes, checkpoints and source credit.
  Revisit methods after the timing and fixed comparisons. Extra-split confirmation
  remains necessary before claiming the reused validation gain generalizes.

## D-S003 — Snapshot the 89% checkpoint for requested submission inference

- Date: 2026-12-03. Status: authorized; verification pending.
  Inference ID: S003-convnext-finetuned-submission-v1.
- User requested a submission CSV from the approximately 89% model. Current E015
  best is epoch 3, 950/1066 = 89.1182% local validation; the ten-epoch run continues.
  Copy the current checkpoint and recorded validation predictions to a separate
  immutable inference directory, then validate that snapshot before test inference.
- Reason: an in-progress trainer can replace best.pt. A fixed source and checksum
  make this specific submission reproducible without waiting for later epochs.
  Alternative: wait for training completion; the user requested the current model.
- Preserve saved class order, deterministic input policy, sample ID order/schema
  and earlier submissions. Save full validation reload parity and artifact hashes.
  No fitting or settings selection uses test data. Kaggle upload is not performed.
- Revisit after the final E015 result only by creating a new inference artifact;
  never relabel or replace S003 as if it came from a later checkpoint.

### D-S003 outcome

S003 completed with 1,340 format-validated predictions from the fixed epoch-3
checkpoint (950/1066 validation, full-image reload exactly reproduces all labels
and probabilities). The CSV and model snapshot hashes are in the S003 note and
compact metadata. Earlier submission files remain unchanged. Task-owned training
jobs were temporarily paused for CSV inference and resumed; retain that timing
qualification in E015/E017 notes. No Kaggle upload or leaderboard result is claimed.

## D-E019 — Learn a joint frozen-feature classifier within the CPU budget

- Date: 2026-12-03. Status: predeclared. Run suite E019-feature-fusion-v1.
- Choice: reuse the two independent frozen backbones' extracted features. Per-image
  unit-L2-normalize each block, concatenate, fit a bounded three-C multinomial L2
  classifier suite. Compare a similarly normalized ConvNeXt-only suite to separate
  head/normalization changes from additional feature information. Exact settings
  and six candidate IDs are in the note/config before any fusion result is seen.
- Reason: richer joint features can support a new fitting-only decision boundary;
  simple probability averaging has already discarded most embedding information.
  This is a hypothesis, not evidence of a five-point gain. No normalization
  statistics, coefficients or hyperparameters are fitted on test data.
- Alternatives: full-network augmented CPU training or a larger backbone. The
  E018 contended profile measured two timed 224px batch4 steps averaging 5.0444s,
  projecting 89.62 training-only minutes/epoch before decoding/validation/I/O.
  This is an approximate contended timing, not a dedicated-machine benchmark.
  Feature fusion needs no further image pass for fitting and fits the few-hour budget.
- Preserve class order, exact shared IDs and all outcomes. Export source checksums,
  warning/convergence records, head parity and a standalone two-encoder checkpoint;
  verify its actual full-image behavior before claiming a reproducible result.
- Revisit after the fixed suite. ConvNeXt V2 Base is a potential later same-size
  ImageNet-only candidate; it remains unmeasured in this checkout.
  Codex implements at Spencer's request.

## D-E020 — Compare different classifiers on the verified strong features

- Date: 2026-12-03. Status: predeclared. Suite E020-classifier-screen-v1.
  User explicitly requested multiple new models, including SVM, within the few-hour
  CPU limit. Prioritize reusable cached features over another costly encoder pass.
- Fit the six fixed recipes in the E020 note/config: linear/RBF SVM, ridge,
  extra trees and two cosine KNN settings. The historical RGB-feature SVM is
  preserved; this tests a different representation and does not overwrite it.
- Per-image L2 normalization fits no validation statistics. Margin classifiers get
  fitting-only three-fold sigmoid calibration so saved probabilities are genuine
  calibrated outputs. Use the same shared fitting/validation IDs and class order.
  No test data enters fitting, calibration or algorithm selection.
- Motivation: nonlinear/local boundaries or different regularization may improve
  generalization over the existing AdamW linear head. Some models may regress;
  record them all. This is a bounded family comparison, not an open grid search.
- Save exact source/feature hashes, environment, every outcome and warnings,
  calibrated fold IDs, probabilities and serialization parity. Export a selected
  standalone encoder/classifier bundle and verify full-image reload. Select by
  accuracy, then log loss, then declaration order; compare with both the frozen
  reference and final fine-tuning outcome. Do not promise five percentage points.
- Alternatives: bigger encoders or long full-network training. Keep the already
  running E015/E017 experiments; leave the proposed V2 screen unexecuted while
  prioritizing this explicitly requested lower-cost comparison.

## D-E021 — One newer backbone at comparable size

- Date: 2026-12-03. Status: predeclared; E021-convnextv2-frozen-v1.
  User asked whether to switch models and then explicitly requested multiple
  different candidates. E020's six head recipes are already measured; add only
  one same-sized backbone test if early CPU timing fits the remaining window.
- Pin convnextv2_base.fcmae_ft_in22k_in1k to official Hub revision
  9e250ed8f88b436472d2b24af26f82a8aa8c719d. The model card documents ImageNet-1k
  FCMAE pretraining followed by ImageNet-22k/1k fine-tuning. Record provenance
  per identifier; do not mislabel this as ordinary ImageNet-22k pretraining.
- Keep the fixed E013 frozen-head recipe, shared split/class order, published
  transforms and source hashes. This compares complete pretrained setups and
  does not isolate architecture effects. No extra hyperparameter/view sweep.
- Motivation: published V2 Base is 88.7M parameters/15.4GMAC at 224px, comparable
  with existing Base (88.6M/15.4GMAC). ConvNeXt-Large is roughly 2.2x nominal
  compute; avoid that larger CPU allocation. These are model-card costs, not
  measured scene gains or CPU-runtime guarantees. Exact card:
  https://huggingface.co/timm/convnextv2_base.fcmae_ft_in22k_in1k
- Bound extraction to two CPU threads, inspect early ETA, and preserve any
  resource failure. Require unchanged-encoder and full-image checkpoint checks.
  Keep S003's requested epoch-3 submission unchanged. No +5-point improvement
  is assumed. Revisit after the fixed result, within the few-hour compute budget.

## D-E022 — Time-bounded screen of the user's twenty exact backbones

- Date: 2026-12-03. Status: provenance audit/planned execution. User explicitly
  requested the twenty identities in src/backbone_catalog.py and retained the
  few-hour CPU limit. Run feasible candidates, not an unbounded all-night sweep.
- Reuse only an exact existing checkpoint result. Treat the new 224px DeiT and
  resnet50.a1 weights separately from prior same-family runs. Freeze the E013
  head recipe, class order and shared split; retain published per-checkpoint input
  transforms. Keep unavailable identifiers visible instead of replacing tags.
- Fetch/hash official cards/configs and pin revisions before using weights. Review
  full checkpoint provenance and distillation teachers where applicable. Unclear
  provenance is a deferral, not evidence of course permission or a model failure.
- Profile architecture forwards on fitting records before expensive downloads;
  estimate extraction + full-image reload and preserve the remaining budget for
  running E015/E017 and their comparisons. Use a safety margin. Completed runs get
  real metrics and source/encoder/reload evidence; deferred runs have no scores.
- Generalize saved backend metadata so timm ResNet50 cannot be confused with the
  legacy Torchvision ResNet50 loader. Preserve original checkpoint compatibility.
  Apply model_args from pinned configs for exact offline reconstruction and
  explicitly identify the Torchvision ShuffleNet enum. Alternatives: overnight
  all-twenty execution (declined by user) or only the old architectures.
- E021 stays unexecuted/planned; prioritize the explicit requested catalog. No
  guarantee of a five-point gain. Codex performs implementation and local execution
  at Spencer's request; do not infer other member contributions.

### 2026-12-03 measured update — E015 / E016

E015 completed ten epochs and selected epoch 5: 951/1066 (89.2120%), versus
947/1066 frozen. Independent state verification confirms all 311 frozen tensors
unchanged; full-image reload preserves all validation predictions. E016's
predeclared equal-weight control/fine-tuned ensemble scored 949/1066 (89.0244%).
Keep the stronger single fine-tuned checkpoint: averaging did not improve it.
These measurements do not support a five-percentage-point gain. Revisit ensembles
with independently different encoders under E014/E017, without tuning E016 weights
on this split. Codex executed and verified both; per-run notes and local artifacts
contain the evidence. The immutable S003 epoch-3 submission remains unchanged.

### 2026-12-03 measured screen update - E022

The bounded screen exited before 20:00 with no Python workers left. Four new models completed and passed full-image reload (946, 859, 818 and 655 correct out of 1066); none exceeded the independently verified ConvNeXt frozen control (947) or fine-tuned/SVM candidates (951). Eleven time deferrals, one provenance deferral and three compatibility failures are explicit in experiments/metrics/E022-architecture-screen-v1/status.json. Preserve those failures rather than infer model quality. Revisit Swin attention-buffer filtering and MobileNet/VGG feature adapters in separate documented retries if authorized time is available. Codex performed this implementation and execution; source cards/configs were audited before weights were fitted.

## D-E023 - Complete the remaining requested backbones without a deadline

2026-12-03, proposed execution. Spencer explicitly removed the CPU time limit.
Run E023-architecture-completion-v1 sequentially, preserving E022 history and
reusing only exact completed identities with checked checkpoint hashes and reload
verification. Retry its three compatibility failures under new IDs; do not assign
accuracy to failed profiles. Keep the committed split, 30 fixed head epochs,
published input policies, seed and permitted checkpoint revisions unchanged.
Use four CPU threads and batch eight; no Jason-trained checkpoints or test fitting.
No measured gains are claimed before runs. Codex implements, executes and verifies.

The adapter now takes the pooled classifier input width from get_classifier().in_features:
MobileNet's backbone num_features differs from its final pre-logit width, while
VGG's published width describes its retained 4096-dimensional pre-logits rather
than its 512 convolution channels. Validate the config against either documented
width and verify actual pooled outputs; retain all pretrained pre-logit layers.
For Swin V2 use its pinned timm version's official checkpoint_filter_fn, followed
by strict full ImageNet state loading. This regenerates nonpersistent attention
buffers and applies official key compatibility; learned tensors must still load.
Alternatives rejected: strict=False, arbitrary dropping of mismatched learned
weights, fabricated far-future deadlines, or silently rerunning completed models.
Verify model outputs and offline checkpoint restoration before the full screen.
BEiT remains deferred pending explicit course permission for tokenizer provenance.
Revisit any remaining runtime failure individually with its traceback preserved.

D-E023 implementation qualification: use get_classifier().in_features only for the two affected MobileNetV4/VGG families; all other adapters retain their existing num_features behavior, including dual distillation heads. All eighteen approved timm identities passed real untrained image-forward shape checks (one fitting-sized synthetic image each, no accuracy claim). Swin's actual pinned ImageNet safetensors loaded strictly after the official filter and produced finite outputs. Original 36 tests passed; projected-width regression coverage was added before execution.

2026-12-03 D-E023 clarification: Spencer confirmed no explicit BEiT tokenizer permission and requested leaving BEiT deferred. Complete the other approved catalog entries without a deadline.

## D-E024 - Prioritize fitting-only linear-SVM settings search

2026-12-03, proposed/unmeasured. Spencer requested pausing remaining backbones
after ResNeXt, searching better linear-SVM settings, then resuming backbones.
A PID/create-time-guarded one-use monitor will suspend only the E023 worker once
ResNeXt's full-image verification exists; preserve in-memory scheduler state and
resume the same guarded worker after SVM fitting and full-image verification.

Use verified E015 frozen ConvNeXt fitting features, committed split and classes.
Predeclare C=[0.03,0.1,0.3,1,3,10,30], class_weight=[None,balanced], and either
existing per-image L2 features or fitting-only StandardScaler followed by L2.
Evaluate all 28 settings with three stratified fitting-only folds (seed 42),
record every fold and convergence warning, exclude unconverged settings. Select
highest pooled fitting-CV accuracy, ties smaller C then no extra scaling then
unweighted classes. Fit sigmoid calibration for the selected pipeline using only
fitting folds (three folds, ensemble=False); evaluate the main validation once.
This limits further selection on the repeatedly inspected validation split.
Alternative: choose the best of 28 main-validation scores (rejected for additional
selection bias); merely rerunning the same C=1 setting was declined by Spencer.
Save a standalone compatible encoder/SVM bundle, round-trip and full-image parity,
actual code/source hashes, CV IDs and results. No test fitting/inference, no
promised gain over E020's 951/1066. Codex implements, executes and verifies.
Revisit preprocessing or representations only as a separately recorded experiment.
## D-E025 - Train the SVM on the independently fine-tuned encoder features

2026-12-03, proposed/unmeasured. Spencer explicitly requested this follow-up after
E024's fitting-CV-selected settings scored 950/1066, versus E020's 951. Keep E023
paused until this SVM phase and verification complete, then resume remaining
backbones. E025-finetuned-features-v1 extracts new pooled features from the saved
E015 epoch-5 encoder. Reuse original float32 activations only after checking the
exact frozen-prefix digest, classes, shared split, input policy and source, all
IDs/targets, and sampled full-image prefix parity. Run the fine-tuned final stage
and its pooling in eval mode; do not reuse original ImageNet pooled features.
Check cached fine-tuned scene-head predictions against E015 validation outputs;
bind the new feature file to the exact fine-tuned checkpoint SHA256. No encoder
retraining, random augmentation, Jason-trained checkpoint or test fitting.

E026-finetuned-linear-svm-search-v1 repeats the same predeclared 28-setting,
fitting-only three-fold SVM search and calibration as E024, changing only the
fixed encoder representation. Select by fitting-CV accuracy before evaluating
main validation. Important limit: this encoder was trained using all fitting
labels and its epoch was selected on the shared main validation. Inner CV thus
compares heads conditional on that already learned encoder; it is not an unbiased
end-to-end CV estimate or independent confirmation. Report that limitation and
paired actual main-validation changes. Save bundle and full-image parity before
resuming E023. Alternatives: more C tuning on the unchanged features (E024 did not
improve), or expensive full encoder retraining (not required for this test).
Codex implements, executes and verifies; gains remain unmeasured until runs finish.

D-E025 cache-check retry: v1 failed a single-image versus batch-eight CPU prefix comparison (23/165888 values, max absolute difference 2.90275e-5). Preserve that failure. E025-finetuned-features-v2 matches original producer batch shapes for first/last full-image checks, retains the same 1e-5 absolute tolerance, and hashes the producer config. E026 will use v2 only after verification. No score is claimed from failed extraction.


D-E025 v2 failed before numerical comparison on tuple/list ID-container equality. Correct the check to compare normalized ID values in v3; preserve both failed traces. This is an implementation correction, not a modeling change. E026 uses only a verified v3 cache.

## D-E027 - Fixed three-backbone voting after the fine-tuned SVM

2026-12-03, predeclared before E026 main-validation results. Spencer requested
combining models to vote after the current SVM, then continuing the remaining
backbones. E027-three-model-voting-v1 uses E026's selected SVM regardless of its
score, E022 EfficientNetV2-M, and independent E017 DeiT-384. Do not count multiple
ConvNeXt heads as separate diversity votes. Fixed equal weights; no member,
weight, threshold or calibration search on the main validation split.

Compare soft voting (mean class probabilities) with hard voting (one top-class
vote/member). Hard ties use the highest mean probability among tied classes,
then fixed class order. Export hard vote counts/fractions as voting diagnostics,
not calibrated class probabilities; do not claim a comparable hard-vote log loss.
Use only aligned shared-validation IDs/classes/labels, preserve member hashes,
report paired changes versus E026 and each member, and verify the combined image
inference against cached member probabilities and both voting outputs. No test
fitting or test inference. Earlier two-model averages regressed, so gains are
unknown. Codex implements, executes and verifies. Keep the stronger standalone
models. Resume the paused E023 worker after this requested ensemble phase.
## D-E028 - Diagnose category strengths and learn smoothed category weights

2026-12-03, predeclared/unmeasured. Spencer requested category strengths/weaknesses
and greater category-specific voting influence. Diagnose precision/recall/F1,
support and common confusions for completed independent local models. Validation
category reports are descriptive only and must not determine weights.

For the controlled weighting test use E020's frozen-ConvNeXt calibrated C=1 SVM,
E022 EfficientNetV2-M and E017 DeiT-384. This changes the ConvNeXt member versus
E027, so report a matched equal-weight baseline with these exact three members;
do not attribute member replacement gains to category weighting. Exclude the
fine-tuned encoder from weight estimation: it saw all fitting labels, making
head-only out-of-fold diagnostics optimistic (E026 illustrates this).

Generate three stratified fitting-only outer folds, seed 42. Refit SVM with its
original C=1, unit-L2 features and fitting-only inner three-fold sigmoid calibration.
Refit neural heads on raw frozen features using original AdamW .001/.0001,
batch 128, seed 42, exactly 18 epochs (each deployed head's already selected epoch),
without outer-fold epoch selection. Fixed external ImageNet encoders never see
course labels. Save actual fitting/heldout IDs and OOF predictions; no main
validation data enter head fits or weight estimation. Prior model/epoch choices
already used this repeatedly inspected main validation, so no independent test
or unbiased end-to-end model-selection estimate is claimed.

Predeclare per-model/per-class quality q=(2TP+32*global_accuracy)/(2TP+FP+FN+32).
Set class weights proportional to q^4 across models. This shrinks sparse-category
F1 toward model-wide accuracy and limits noisy category extremes; no smoothing,
exponent or model-weight search. At inference multiply each class probability
by its model's weight for that class, sum across models and normalize over classes;
never condition on unavailable true labels. Compare equal and weighted results
on the main validation only after weights are saved. Verify full-image inference
and preserve member/weight hashes. No test fitting/inference. Codex implements,
executes and verifies. Resume remaining E023 backbones after requested ensemble
work. Revisit only with new fitting evidence, not validation-weight tuning.
## D-E029 - Discriminant analysis using model predictions as features

2026-12-03, predeclared before E028 outcomes. Spencer requested discriminant
analysis after category weighting. E029-discriminant-stacking-v1 will reuse
E028's exact three frozen-backbone members and fitting-only OOF probabilities.
Concatenate each member's class probabilities after dropping its last class
(the sum-to-one constraint makes that coordinate redundant). Fit two fixed
pipelines: StandardScaler + LDA(solver=lsqr, shrinkage=auto), and StandardScaler +
PCA(20 components, full SVD) + QDA(reg_param=0.5). Class samples are fewer than
198 concatenated feature dimensions, motivating shrinkage and reduced QDA
covariance dimension. No parameter search or main-validation fitting/selection.

Fit preprocessing and discriminants only on fitting OOF outputs and fitting
labels; never train a stacker on base models' in-sample predictions. Evaluate both
on existing main-validation member predictions after fitting. Export both bundles,
round-trip predictions, and re-evaluate using the fresh full-image member
probabilities saved by E028 verification (with exact ID/class/checkpoint hashes).
This avoids repeating unchanged expensive encoders while executing the new meta
models on actual reloaded-image outputs. Prior base-model/epoch choices reused
main validation, so results are not independent test confirmation. No test data.
Codex implements, executes and verifies. Resume remaining E023 models afterward.
## D-E030 - One strongly regularized discriminative probability stacker

2026-12-03, predeclared/unmeasured. Spencer asked for further improvement based on
E028 category weighting (958/1066) and E029 LDA/QDA (951/938). Test one fixed
StandardScaler + multinomial LogisticRegression(C=0.1, solver=lbfgs,
max_iter=2000, tol=1e-4, random_state=42) on the exact E028 fitting-only OOF
probability features, dropping each member's last redundant probability as E029.
Strong L2 regularization limits capacity with 198 inputs / 67 classes. Unlike the
Gaussian discriminants this directly fits conditional class probabilities.
No regularization, feature or threshold search on main validation; fit scalers
and classifier only on fitting OOF rows and evaluate once. No claimed gain yet.

Extend the existing stacker CLI to select a declared method and decision ID,
preserving LDA/QDA defaults and old artifacts. E030-logistic-stacking-v1 reuses
E028's fresh verified member-probability file for reload verification, avoiding
new encoder passes. Treat convergence warnings as failed training, not measured
improvement. Preserve the stronger category ensemble unless this test improves
it. Prior main-validation model selection remains a limitation. Codex implements,
executes and verifies. No test data; resume E023 after the requested stack checks.
## D-E031 - Prioritize current-model training toward at least 92 percent

2026-12-03. Spencer explicitly revoked resuming outstanding backbones and requested
continuing improvement of current models to at least 92% on the committed split.
Keep E023 suspended; do not follow older notes that say to resume it. At 1066
validation examples this means at least 981 correct, 23 above current E028's 958.
No change to validation membership/labels, test fitting, or validation-derived
weight/threshold search is authorized by the target. Report actual results;
92% is a target, not a promised outcome.

Evidence: E015 center-view fine-tuning drove fitting loss from .057 to .0015 but
validation peaked at 951/1066 and subsequently plateaued. E024/E026 SVM settings,
LDA/QDA/logistic stacking did not beat category weighting (958/1066). Focus on
augmentation and regularized representation training, not more small combiner
variants. Preserve all completed models and the fixed E028 ensemble.

Proposed CPU-feasible next experiment: create four reproducible augmented fitting
views through the unchanged ConvNeXt prefix (random resized crop at published
288px, scale .7-1, ratio .8-1.25, horizontal flip .5, mild color jitter). Keep
original center cache as a fifth view. Cache one deterministic flipped validation
view for inference-only TTA. Never augment fitting from main-validation IDs.
Validate frozen-prefix digest, source/checkpoint/input policy, IDs/targets and
sampled image/cache parity, with hashes. Sample one cached view per fitting image
per epoch (deterministic cycling with per-image offsets), avoiding five times
training cost. Start from our E015 epoch-5 checkpoint, train only stage 3 and head
for 20 epochs: AdamW stage/head LR 1e-5/1e-4, decay .05, label smoothing .1,
cosine decay to .1 of initial LR, batch16, CPU4, float32. Select center-validation
accuracy including epoch0; ties keep earliest. After selection, evaluate fixed
center/flip mean and a predeclared 50/50 mean with E028's category ensemble.
No inference-weight search. Fixed cached views limit diversity versus fresh
per-epoch augmentation; this is the CPU/storage tradeoff (about 12GB new cache).
Choices remain proposed until actual runs. Codex implements, executes and verifies.
Revisit deeper trainable layers only if this regularized augmented run plateaus.

D-E031 training clarification before execution: maximum20 epochs, with early stopping only when center validation reaches >=981/1066 (the user's explicit target). Complete verification even if stopping early. The predeclared fixed blend is 50% selected-checkpoint center/flip TTA and 50% immutable E028 weighted predictions. No new blend or inference-parameter search.


2026-12-04 D-E031 pre-training refinement: add trainable-parameter-only exponential
moving average (decay .999, update after each optimizer step). Evaluate raw and
EMA center checkpoints each epoch, selecting highest center accuracy; ties keep
earliest epoch, then raw within an epoch. This is declared before any E032 fitting.
EMA touches only stage3 and scene-head parameters, preserving exact frozen-prefix
bytes/cache validity. It stabilizes updates at little extra CPU cost; gain is
unmeasured. Do not average frozen tensors or buffers. Full-image checks still
apply to whichever state wins. The old config-hash-guarded waiting launcher was
stopped before cache completion (no training had begun) and will be replaced with
a launcher guarding the updated declared config. The augmentation cache recipe
and active cache job are unchanged. No validation-derived EMA decay search.

2026-12-04 measured E028-E030 update: category weighting958/1066 (89.8687%),
matched equal952, versus E027's different-member ensemble956. LDA951, QDA938,
and the single fixed logistic stacker952 did not improve it. All reload/fresh
image-output checks passed. Preserve E028 as current best; no 92% claim. Exact
weights, category evidence, diagnostics and verification are archived under
experiments/metrics/E028-category-voting-v1 through E030-logistic-stacking-v1.
The E031/E032 augmentation/EMA implementation passes51 tests, including synthetic
end-to-end training/export/TTA/reload; real E032 fitting has not started yet.

## D-E032 - One bounded nonlinear stacking test during cache preparation

2026-12-04, proposed/unmeasured. Under Spencer's >=92% current-model objective,
use spare CPU2 while E031 caches on CPU4. Test E033-hist-gradient-stacking-v1:
HistGradientBoostingClassifier(learning_rate=.05, max_iter=60, max_leaf_nodes=7,
max_depth=3, min_samples_leaf=20, l2_regularization=2, max_bins=63,
early_stopping=False, random_state=42). Fit only E028 fitting OOF predictions;
no parameter search, main-validation fitting or test data. Unlike Gaussian or
linear meta-models it can condition trust on interactions between confidences.
Keep all 67 probabilities per member (201 features): tree splits benefit from
the redundant last-class score; covariance-based methods keep their original
198-coordinate rule. Preserve member/class ordering and explicit feature-rule
metadata. Verify on the same hashed fresh full-image member outputs; no new
encoder inference. Augmentation cache and queued E032 recipe stay unchanged.
Record a negative result honestly; no gain is assumed. Do not resume E023.
Codex implements, fits and verifies this bounded concurrent experiment.

## D-E033 - Stronger feature-space regularization from the independent control

2026-12-04, proposed before execution. E032's first three epochs classify
99.65-99.98% of augmented fitting views correctly, yet raw center validation is
932/938/941 and EMA 949/950/948, below the initial951 and best ensemble958.
Let its declared20-epoch experiment finish. Prepare E034-manifold-mixup-v1 as a
sequential follow-up, keeping E023 suspended. Avoid concurrent fits because only
about2GB physical memory was free with E032 active.

Hypothesis: starting from the independent frozen-backbone control, rather than
the already fitting-label-adapted E015 final stage, and interpolating cached
activations/targets will discourage memorization. Use the same five E031 views,
one/image/epoch, batch16,20epochs, AdamW stage/head LR1e-5/1e-4, weight_decay.05,
cosine final factor.1, EMA.999, CPU4. Apply manifold mixup before stage3 on every
batch: lambda~Beta(.4,.4), one fitting-batch permutation, weighted cross-entropy
of its two fitting targets; label_smoothing0. Report weighted mixed-target
accuracy as a training diagnostic, not ordinary image accuracy. Seed mixing
independently from view/loader RNG. Retain epoch0, raw/EMA selection and target
stop, then fixed center/flip mean and 50/50 E028 blend exactly as E032. No new
validation weight search. This combined training recipe is not an isolated
causal estimate of mixup; gains remain unmeasured. Alternatives are deeper
unfreezing (more CPU and a new cache) or continued head/combiner searches (recent
negative evidence). Revisit deeper training if both augmented recipes plateau.

Cache reuse with a different initial final stage is permitted only by an explicit
config opt-in and pinned cache-producer checkpoint hash, plus exact equality of
frozen-prefix digest, pretrained source, preprocessing, class order, split,
augmentation policy, IDs/targets and every cache file hash. The independent
control was previously verified to preserve the same prefix. Check its own
initial predictions, not E015's. Preserve both initial checkpoint hashes in
artifacts and verify all non-stage3/head tensors unchanged after training.
No Jason-trained checkpoints, new external weights, test fitting or test labels.
Codex implements, executes and verifies at Spencer's >=92% request; repeated main
validation inspection limits generalization claims. Never report92% without981
correct and successful fresh-image verification.

## D-E034 - Conditional deeper adaptation of the existing ConvNeXt

2026-12-04, planned/unmeasured. Prepare a deeper training path while E032 runs;
execute only if E032 and queued E034 finish verification below981/1066. Both use
only the final three ConvNeXt blocks, so they cannot adapt the preceding scene
representation. E035-deeper-prefix-cache-v1 / E036-deeper-mixup-v1 will start from
the same independent E015 frozen control and unfreeze the last6 of27 stage2
blocks plus stage3 and scene head. This is the same approved ImageNet checkpoint,
not a resumed/new backbone. No Jason-trained weights or test data.

Build fresh caches after stem/stages0-1/stage2 downsample/first21 blocks; the old
post-stage2 cache cannot support gradients through those last6 blocks. Reuse the
declared four fitting augmentation policies and original center view, center/flip
validation, deterministic ID/view seeds, exact class/split/source/hash checks and
sampled first/last image parity. Cache shapes remain512x18x18; expect~16GB new
storage and substantially more CPU time. Old caches/artifacts remain intact.

Predeclare20max epochs, CPU4, batch8 (reduce deeper backward activation memory),
AdamW stage2-tail/stage3/head LR5e-6/1e-5/1e-4, decay.05, cosine final factor.1,
manifold mixup Beta(.4,.4), label smoothing0, trainable-only EMA.999. Raw/EMA center
selection includes epoch0, earliest ties; stop at981correct. Fixed center/flip
TTA and50/50 E028 blend follow selection. Guard exact trainable parameter names,
leaving all earlier parameters/buffers byte-identical. Verify exported fresh-image
center/TTA/ensemble outputs. This combined deeper recipe is exploratory, no
attribution or measured improvement claimed. More costly than E034, but directly
addresses a representation bottleneck; use only after the cheaper queued run.
Codex implements/tests/executes at Spencer's request. Revisit on actual completed
training evidence; repeated validation selection remains a limitation.

## D-E035 - Add the already completed ViT as an ensemble diversity test

2026-12-04, predeclared/unmeasured. E037-four-model-category-v1 adds the completed
E023 ViT-Base AugReg ImageNet21k->1k (927/1066, verified frozen encoder) to E028's
three members. This tests additional encoder information, rather than another
meta-classifier on the same three outputs. No outstanding backbone is resumed.
Reuse the exact category-weight rule (prior32,power4,three fitting-only folds,
seed42); refit the same frozen-feature heads/OOF SVM and add a ViT head with
25fixed epochs (its previously selected epoch, not selected on outer-heldout
folds). Original heads remain unchanged. No new parameter/member subset search.
Export matched four-member equal and category-weighted predictions, compare
descriptively against E028958, and verify all member and combined full-image
outputs. Member/epoch choices reused main validation, so results are not an
independent test estimate. No test fitting or new weights/data.

Use CPU2 for these small fitting-OOF head fits and CPU2,batch4 for image reload
verification (one encoder resident at a time), alongside E032CPU4. This is a
bounded completed-model diversity check; the sequential E034/E035/E036 training
plan and fixed E028 blends stay unchanged. Gains are unknown. Codex implements,
executes and verifies at Spencer's ongoing improvement request. Retain stronger
previous artifacts if the addition regresses; revisit only on training evidence.

## D-E036 - Linear SVM on complementary completed-model embeddings

2026-12-04, proposed before fitting E038-multifeature-svm-v1. E037's four-member
cached validation966 versus E028958 suggests the completed ViT adds information
(fresh-image verification is still running). Test a richer feature classifier:
concatenate per-image unit-L2 embeddings from the same four frozen encoders,
in E037 member order. A joint linear SVM can exploit information discarded by
each67-class probability vector. Unlike E019's two-member logistic fusion, use
all four completed frozen models and choose regularization on fitting folds.

Predeclare C[.1,1,10] x scaling[none,StandardScaler+rowL2], class_weightNone,
three stratified fitting-only folds seed42, same converged-only accuracy/smallerC
tie rules and sigmoid calibration as E024. No encoder adaptation, main-validation
fitting or validation-selected hyperparameters. Report six fitting-CV results,
selected settings and one main-validation score; retain old models on regression.
Extend existing SVM bundle/inference to ordered component checkpoints and
dimensions while preserving old single-encoder bundles. Verify fresh-image
features, probabilities and labels plus reload hashes. CPU2, imagebatch4;
execute after E037 verification to avoid three concurrent memory-heavy jobs.
No outstanding backbone resumes; E032/E034/deeper queue unchanged. Codex
implements, executes and verifies. Gain is unmeasured and repeatedly inspected
validation is not an independent test. Revisit on actual fitting/validation evidence.

2026-12-04 artifact refinement for upcoming E034/E036: preserve the actual fresh
center/TTA/ensemble prediction CSVs and hashes after image parity checks, in
addition to cached predictions and maximum differences. This allows subsequent
declared comparisons to reuse verified image outputs without re-running unchanged
encoders. It changes no training, selection, inference or weighting settings.
The already running E032 retains its original source snapshot/verification format.

E038 artifact refinement before fitting: its multi-encoder evaluation also saves
fresh pooled feature blocks with IDs/targets/classes/split, ordered component
dimensions and source-checkpoint hashes. Bind that file's SHA256 to the successful
reload-verification report/bundle hash. This enables later declared heads to reuse
actual image outputs from identical frozen encoders without repeating expensive
passes. No changes to training, selection or classifier predictions; no test
feature export. Single-encoder inference remains compatible.

2026-12-04 D-E035 measured outcome: E037 weighted966/1066 (90.6191%), equal962.
All four fresh-image member labels and both ensemble labels match; max difference
2.856e-6. Relative to E028958:20 corrections,12 regressions, net8. Preserve E037
as the current verified best; the target remains981correct. Archive exact source,
weights, fitting folds and verification. This supports adding completed-model
diversity, not an independent test or causal claim about ViT alone. E038 is fitting
the declared four-embedding SVM; no measured gain from that run yet.

## D-E037 - Shrinkage discriminant analysis on full frozen embeddings

2026-12-04, proposed/unmeasured. E039-embedding-lda-v1 applies the already tested
StandardScaler + LDA(solver=lsqr,shrinkage=auto) directly to E038's four normalized
embedding blocks. E029 used198 probability coordinates from three members;
this comparison retains all3840 feature coordinates from four completed frozen
encoders. Shared within-class covariance can model correlated embedding noise
that a linear max-margin head handles differently. One fixed method, no
validation parameter search or PCA/regularization sweep. Fit only4261 fitting
embeddings/labels, never validation/test. Preserve explicit component order,
dimensions, class/split/input hashes and standalone classifier bundle compatibility.

Run CPU2 after E038 completes full-image verification, avoiding a third concurrent
large job. Reuse E038's actual fresh-image feature file only after checking its
SHA256 against the successful verifier, originating bundle hash, exact ordered
source checkpoint hashes, IDs/targets/classes/split and dimensions. Apply the
reloaded new LDA head to those fresh blocks, require probability/label parity
against cached validation, and record actual outcomes (including warnings/failure).
This avoids repeating unchanged image encoders, not the new classifier check.
Archive source/environment/metrics. Earlier head choices used main validation;
no independent test claim or assumed gain. E023 remains paused and the declared
fine-tuning queue stays intact. Codex implements, executes and verifies.

2026-12-04 D-E031 measured E032 outcome:20epochs completed, epoch0 retained.
Center951,TTA950,fixed E028 blend959/1066. No learned update improved the initial
model, so do not attribute the blend's net1correct to augmentation training.
All variants pass fresh-image parity; selected raw state unchanged, checkpoint
1e69d4d16025f1cb793698b2df869c30d3c423be4c7cdda10cd6b45403d93080.
Total119.70minutes. Preserve newer best E037966. E034 mixup has started from the
frozen control947 after exact producer/prefix/hash/ID/policy checks passed.

## D-E038 - Add image context with fixed long-axis three-crop inference

2026-12-04, proposed/unmeasured. E040-context-crop-ensemble-v1 uses the existing
E037 four completed checkpoints. A fitting-only header audit (4261 images,
outputs/fitting_crop_context_audit.json) found2561landscape/461portrait/1239square;
nominal square center crops at crop_pct1 retain80.82% mean/75% median image area,
and59.19% lose at least25% (ignoring resize rounding). Missing room context is a
different information limitation from classifier settings. E032 augmentation
retained epoch0; E038 full-feature SVM961 trails E037966. Test additional image
content while the more expensive current-model training continues.

Keep each member's exact published resize/interpolation/normalization/input size.
Replace only its CenterCrop position: low end, center and high end of the longer
resized-image axis; center the shorter axis, ties choose horizontal. No flips,
resolution changes, new backbones, test fitting or weight search. Fixed three
views, no view selection. For each view compute the original E037 equal ensemble
and its frozen fitting-OOF category-weighted ensemble, then average those complete
per-view distributions equally (normalization occurs within each view first).
The weight estimates remain those of center-view members; no claim they were
re-estimated for this inference policy. Report both predeclared equal/weighted
three-crop outputs against their matched center controls; retain stronger models.

Reuse only E037's hash-verified actual fresh center probabilities with exact
IDs/classes/split/checkpoint order and immutable weights/manifest checks. Run
both additional views through reloaded checkpoints and actual images, save raw
member outputs/hashes and a reproducible view-policy manifest. All three-crop
predictions therefore use actual image outputs. CPU2,batch4 after E039 completes
or records failure, unless a verified current model already reaches981correct.
This costs two extra image passes/member, but no new fitting or cached training
views. Main validation has been repeatedly inspected, so no independent-test
claim. Codex implements/tests/executes at Spencer's >=92% request; E023 stays paused.

D-E038 exact computation reuse before execution: for square original images and
members whose actual deployed checkpoint policy is timm_published_eval with
square input,crop_modecenter,crop_pct1, all three crop positions are identical.
Reuse that member's verified center probabilities for those rows only; compute
every other image/view normally. Check the deployed member file hash before
reading policy metadata, including embedded encoder policies for SVM bundles.
Record per-member/view computed and reused counts. ViT's crop_pct.9 square views
are different and must still run. This changes no probabilities mathematically;
synthetic prediction re-evaluation computes all views to check the optimized path.

2026-12-04 measured E038/E039: joint-feature SVM961/1066, chosen entirely by fitting
CV; full-image labels match, max difference5.320e-7. Fixed full-embedding LDA943,
no warnings, reloaded head on provenance-checked fresh image features matches all
labels, max difference2.606e-6. These do not beat E037966. Preserve negative
outcomes and all bundles/reports. E040 context pipeline passes synthetic image
evaluation/prediction tests, normalization-order and source/geometry guards; all
63 project checks pass. Actual published-policy low/high shapes preflight passes:
ConvNeXt288,EfficientNetV2-M480,DeiT384,ViT224. Real E040 gains remain unmeasured.

## D-E039 - Low-capacity confidence calibration on fitting OOF predictions

2026-12-04, predeclared/unmeasured. E041-temperature-voting-v1 reuses E037's exact
four members and fitting-only OOF probability tables. Neural softmax heads and
the calibrated SVM need not have comparable confidence scales; existing F1-based
category weights use hard predictions and do not correct that scale. Prior
high-dimensional discriminant/linear stacks did not improve the verified966.
Test a lower-capacity correction with four temperatures, leaving each member's
argmax/class accuracy unchanged. Minimize each member's fitting-OOF NLL over
log-temperature in[log(.25),log(4)] using deterministic bounded scalar optimization.
Apply softmax(log(clip(p,1e-15,1))/T), then the original E037 category weights.

Also predeclare one global-weight refinement after temperature fitting: optimize
four log-multipliers in[log(.25),log(4)] from zero using L-BFGS-B,max_iter200,
minimizing fitting-OOF ensemble NLL + .01*mean(log_multiplier^2). Multiply original
category weights by these positive model factors and normalize within each
class. No parameter grid/restarts/main-validation fitting. Report temperature-only
and temperature+global variants; save fitted parameters before reading validation
member probabilities. Check OOF rows/classes and disjoint fitting-fold coverage,
source hashes/order/split. Meta-fitting NLL is not independent CV performance.

Verify both reloaded manifests on E037's hashed actual fresh-image member outputs,
requiring label/probability parity with cached main validation. CPU1, small arrays
only, alongside existing CPU4 training/CPU2 image inference. No new encoders/data
or test fitting. All gains unknown; retain E037 if these regress.

Predeclare E042-calibrated-context-v1 before either calibration or context outcomes:
apply each E041 calibration variant separately to each of E040's three raw-member
view outputs, normalize the category ensemble within each view, then average
the three distributions equally. Reuse only matching hashed actual image outputs,
CP order/classes/split/base-manifest identity; no refitting or view/weight search.
Run this combination only if the source trials finish below verified981correct.
Export exact inference manifests for both variants. This tests the joint effect
of complementary context and confidence calibration, not another validation-tuned
weight. Codex implements, executes and verifies at Spencer's request. Keep E023
paused; repeated main-validation inspection limits generalization claims.

## D-E040 - Recover interrupted current-model work after machine restart

2026-12-04. Windows booted at04:52:51, terminating E034 after17 completed
epochs and E040 after the complete low crop. Record these original runs as
interrupted/failed; preserve their artifacts. E043-context-recovery-v1 repeats
the unchanged E040 policy, reusing only its completed low-view file after pinned
file/progress/input hashes, exact config, IDs/classes/checkpoint order checks.
Recompute the incomplete high view. No validation-driven policy changes.
E044-mixup-recovery-v1 verifies E034's saved epoch10 raw best (953 cached correct)
with the unchanged cached/full-image center, flip and50/50 E028 blend checks.
No optimizer/EMA state was saved, so this is verification of a partial run,
not exact resumed training or a completed20-epoch run. Conditional E042 will
use the recovered context run. Deeper E035/E036 remain the next training method
if no verified variant reaches981. E023 stays stopped; never relaunch it.
Codex performs recovery at Spencer's request. No new data/checkpoints or gains
claimed. Revisit only after actual verification or another interruption.

## D-E041 - Targeted384 initialization of the current ConvNeXt-Base

2026-12-04 proposed, no gain measured. E045-convnext384-frozen-v1 uses the same
88.6M-parameter ConvNeXt-Base architecture, with the authors' ImageNet22k->1k
checkpoint fine-tuned at384. This changes initialization and published inference
policy (384 squash), not just resizing the old224-trained checkpoint. Exact
timm source convnext_base.fb_in22k_ft_in1k_384, revision
2b2698d86523262ca8065d0957c7f80d963bb43f. Public config/card audited locally;
weights must hash bc0cfafc7d7755e8271f51343c4374725bf6409c0434e64028a863c4aca7d9fe
before deserialization. Card explicitly lists ImageNet22k pretraining/1k fine-
tuning. No external-image/self-distilled/BEiT sources, no Jason scene checkpoints.

Reason: existing low-capacity voting/SVM/calibration gains have plateaued below
981/1066; better spatial representation may help without increasing parameter
count or CPU-only full-backbone training. Alternative larger architectures cost
more CPU/RAM and the outstanding architecture screen remains stopped. Extract
published-policy fitting/validation pooled features; train the existing seeded
frozen head for30epochs, AdamW lr.001/decay.0001/batch128, earliest validation-best.
CPU2,imagebatch4. E046-convnext384-svm-v1 searches six settings on fitting-only
3fold CV: C[.1,1,10],scaling[none,standardize_l2],no class weighting. Reuse exact
shared splits/classes. Verify actual reloaded images before claiming either score.
Retain E037 if worse. Runtime/gain unknown; same architecture still introduces
a new pretrained initialization and repeated-validation selection remains a
limitation. Codex implements/executes at Spencer's >=92% request. Execute only
after current recovery completes below target; no E023 model is resumed.

Predeclare E047-five-model-category-v1 before E045/E046 outcomes: append E046's
ConvNeXt384 SVM to E037's four members and use the unchanged3fold fitting-OOF
q=(2TP+32accuracy)/(support+predicted_count+32), power4 category rule. Equal and
weighted variants both reported, no validation-based weight tuning. Refit the
saved SVM recipe (including CV-selected scaling/C) within each outer fitting
fold, replacing calibration CV with fresh3fold indices local to that fold.
Never reuse the full-fitting calibration index list on a smaller outer subset.
The SVM hyperparameters were selected using all fitting labels, so these OOF
weight diagnostics are conditional on that selection, not nested-CV estimates.
Main validation/test rows never enter fitting. Verify actual fresh image outputs
for every member/ensemble. Retain E037 on regression. New ensemble gain unknown.

D-E041 inference implementation: category ensembles now expose center-only
sample-ordered submission prediction, requiring the immutable manifest/weights
and completed actual-image verification proof. Both original E037 and future
verified E047 use the same exact equal/weighted rule as validation. Synthetic
actual-image/sample-order checks precede use; no real submission execution or
upload is implied by the CLI addition. Preserve the existing S003 CSV.

D-E041 verification efficiency, pre-execution: allow category verification to
compose previously actual-image-verified member outputs instead of rerunning
unchanged encoders. Require complete source proofs, exact current checkpoint
hashes, manifest/weights/raw NPZ or classifier fresh-CSV hashes, shared rows,
targets/classes, and full coverage of the new ensemble's members. Record every
reused source hash and recheck after composition. Never reuse cached-only or
incomplete/unverified results. The output states that image outputs were reused;
it does not claim a new image pass. This can save four redundant E047 encoder
passes while preserving the exact inference rule. Reject on any source change.

2026-12-04 D-E039 measured E041: temperatures[.80214349,.86234265,1.17831983,
1.38709147], fitted-only NLL improved for each member. Main validation temp-only
962/1066, temp+global965, below E037966. Global optimization converged in7iterations.
All source/fold/CP/reload checks pass, actual fresh-output max differences
5.022e-7/3.306e-7. No new best or92% claim. Preserve E037; the previously declared
E042 combination remains conditional on E040 finishing below target and uses
these exact unchanged parameters. No validation-weight fitting or new backbones.

D-E040 measured E044: interrupted mixup best verifies953center/952TTA/962blend, all fresh labels match (max3.252e-7). No new best; keep E037966. Partial17-epoch source is explicitly recorded, not a completed20-epoch trial. E043 context remains active.

## D-S004 - Export current best and stop

2026-12-04. Spencer explicitly requests the best-run CSV, finishing this task and stopping afterward. Select E037 weighted966/1066, tied with verified E043 but fewer passes and earlier selection. Export exact center-view policy; preserve earlier submissions. Archive source/input/output hashes and validate sample schema/order/labels. No further training, retries or queued experiments, and no Kaggle upload. E042 failed on an obsolete E040 reference; preserve failure without retry. Codex executes inference and records actual outcomes.

D-S004 final experiment state: E043 verified963equal/966weighted, tying E037 weighted. E042 failed before scores because the recovery reference_predictions path still pointed at incomplete E040; preserve this Codex configuration failure, no retry. E035/E036/E045/E046/E047 cancelled unstarted by Spencer stop instruction. Target981/1066 was not reached. Existing E037966 remains selected for S004; no experiment process is running.

D-S004 completed: S004 CSV1340 unique sample-ordered id,label rows; source/model/data hashes and old S003 unchanged. Best source remains E037966/1066. No new validation or Kaggle measurement/upload. All queued work cancelled by user; only final process-exit check remains.

2026-12-04 follow-up: Spencer reports89.8% test accuracy for E037. Record this as
user-reported external evaluation, separate from verified local966/1066=90.62%.
Platform, evaluated subset size and exact uploaded file identity were not supplied;
do not infer a test error count from the1340-row export. Preserve the historical
export verification and validation scores. The dated report is stored in
experiments/metrics/S004-E037-category-submission-v1/reported_test_result.json.
The approximately0.82-percentage-point gap does not establish its cause.

At Spencer's request, Codex wrote docs/NEXT_STEPS.md covering the cancelled
deeper-training,384-feature/SVM/five-model plans and failed calibration retry.
Proposed priority now favors stronger frozen features before another long fit,
given the modest measured gains from prior fine-tuning/calibration. This is a
planning recommendation without measured gains. Keep shared splits, fitting-only
selection and exact source checks; test feedback must not become a tuning set.
No model, controller, training or submission was restarted. The stop remains in force.

## D-R001 - Resume the documented improvement plan

2026-12-04. Spencer explicitly says to follow NEXT_STEPS and continue. This
supersedes the stop for the documented current-model work, not the outstanding
E023 screen or deferred BEiT. Reauthorize unexecuted E045/E046/E047 IDs with their
existing notes; no failed/completed ID is reused. Keep S004 and E037 immutable.
Run E045 frozen384 head then E046 six-setting fitting-CV SVM, verifying actual
images after each. E045 extraction and both image checks use CPU4,batch4 because
only one heavy job runs; the E046 CV CPU2 recipe is unchanged. No accuracy gain
is measured yet. Training/head/model selection rules remain predeclared.

Before execution, verify E024's old feature/checkpoint hashes and exact shared
three-fold IDs. Preserve its six CV rows matching E046's fixed C/scaling grid as
the representation comparison baseline. Winner CV scores are selection
diagnostics, not independent nested-CV estimates. Test89.8% remains user-reported
external feedback and is not an optimization input. No test labels enter fitting.

Replace the stale upgrade controller's old waits/consumed recovery flags with
explicit fresh authorization/config-hash checks and a sequential E045/E046-only
schedule. Evaluate E047 after the fitting evidence is available. Deeper training
and a new-ID calibration retry remain conditional later steps; add resumable
optimizer/EMA/RNG training state before deeper fitting. Codex implements and
executes at Spencer's request. No automatic E023 restart or external submission.

## D-R002 - Exact epoch-boundary restart state for future fine-tuning

2026-12-04, planned before deeper fitting. Save raw model, optimizer, scheduler,
EMA, shuffle/mixup/global random states, history and selected-best checkpoint
bytes atomically at epoch zero and after each completed epoch. Embed selected
bytes so a crash between a new-best write and the next epoch-state commit cannot
invalidate the preceding restart point. This uses extra disk I/O/storage but
avoids ambiguous raw-versus-best weights and lost optimizer/EMA history.

Resume into a new reserved run ID from an explicitly SHA-pinned state. Require
the same fitting recipe, initial/cache/ensemble input hashes and frozen prefix;
restore the last complete epoch's selection/history and continue its original
schedule. Never claim exact recovery for historical E034, which did not save
these states. Selected-only verification remains separate. CPU-only RNG coverage
matches this trainer. Test interrupted/resumed versus uninterrupted multi-epoch
mixup including deeper suffixes before any real deeper run. Codex implements
this documented restart prerequisite while E045 feature extraction runs.

D-R002 verification: ten affected tests pass. Actual synthetic-image mixup
training at both suffix boundaries matches uninterrupted training when restarted
from epoch0, epoch1 or the completed epoch2 state, including raw/selected weights,
optimizer, scheduler, EMA and all saved random states. Hash/recipe/embedded-best
corruption guards pass. Full suite:71of72 pass; the notebook-source check finds
saved outputs in independently modified01_data_exploration.ipynb. Preserve those
unrelated notebook edits and exclude them from this commit. No real deeper run
or restart has been performed. Software/source signatures are pinned as well as
the recipe and data inputs.

## D-R003 - Complete the independent calibrated-context retry

2026-12-04. E048-calibrated-context-retry-v2 is a fresh-ID retry of E042 under
Spencer's resumed NEXT_STEPS instruction. Correct both reference_predictions
and reference_run to E043 weighted; retain all E041 fitted parameters and the
original per-view-normalize/three-view-average computation. Preserve the failed
E042 record. No new fitting or encoder pass; source-bound actual image outputs
are reused. CPU1 allows this optional array-only check alongside E045 without
changing the heavy-job sequence. Both predeclared variants reported, gains
unknown. No test-score fitting, new architectures or external submission.

D-R003 completed E048: temperature-only966/1066, temperature+global964/1066.
Both verification checks pass with zero probability difference on the source-
bound actual-image outputs. No new best; retain E037. No further calibration
parameter search is scheduled. E045 remains the only heavy experiment.

D-R001 operational support: a temporary idle-sleep request is bound to the
verified current ConvNeXt controller PID and its creation time. The helper
releases it at controller exit/stop authorization, allows display/manual sleep,
and does not change the persistent power profile. Native API activation
succeeded; no startup service/scheduled task is installed. This supports the
authorized long CPU pipeline without changing any model or selection rule.

D-R001 E045 completed/verified:950/1066, selected head epoch23/30, frozen encoder
unchanged. Actual-image reload matches all labels, max difference1.36e-6. This
beats the original frozen head947 by3 but not the current ensemble966. No new
test score. E046 now performs the predeclared six-setting fitting-CV comparison
on these frozen features; no additional representation change or grid expansion.

D-R001 E046 completed/verified:955/1066; C1/standardize_l2 selected by fitting-only
CV3796/4261. All six candidates converge. Matching E024's exact folds and fixed
six-setting subset gives3776/4261, so new features improve the selected CV count
by20. Actual-image reloaded probabilities/labels match exactly. This is below
E037966 but supplies useful fitting evidence for the predeclared E047 diversity
test. No validation-weight tuning or test-score claim. E045/E046 controller and
its temporary idle-sleep request exited; a new request is bound to the active
E047 controller. Helper kinds remain restricted to the known experiment commands.

## D-R004 - Continue with the conditional deeper experiment

2026-12-04. E047 verified equal968/1066=90.8068%, weighted967/1066=90.7129%.
The two-example increase over E037 is small and below981, so execute the
documented E035/E036 fallback under Spencer's resumed instruction. Reauthorize
the reserved, previously unexecuted IDs. No outstanding architecture is resumed.

Keep the earlier source/control checkpoint, committed split, five fitting views,
last6 stage2+stage3+head, mixup/EMA/LRs, epoch-zero retention and20-epoch limit.
Update only the inference reference before deeper training: select the strongest
currently verified category ensemble, E047 equal968, replacing the unexecuted
recipe's obsolete E028 weighted958. The blend remains fixed50/50 with center/flip
neural TTA; no blend-weight or reference selection using future E036 outcomes.
Pin reference manifest/mode/source hashes and check policy/CSV consistency.
Report center, TTA and blend separately with the actual reference name, preserving
historical E028 comparisons on older runs. No test accuracy is inferred.

E035 cache generation may start while remaining deployment/preflight checks are
completed: its unchanged prefix/augmentation implementation already passed the
boundary/image tests. E036 is gated on a fresh config/source-hashed readiness
record after tests of restart state and exact center/TTA/blend inference. Use a
new controller without consumed recovery waits, CPU4 and temporary idle-sleep
protection scoped to its lifetime. Codex implements, executes and verifies;
Spencer authorized following the plan. New deeper gains remain unmeasured.

D-R004 authorization: automatic approval review rejected preparation/launch
twice, interpreting the earlier no-outstanding-models instruction as blocking
the documented deeper fallback. No deeper job started during those denials.
Spencer then explicitly replied Approved by me; the same operation was accepted
and E035 started. E023 and BEiT remain excluded. E036 remains preflight-gated.

D-R004 implementation/preflight: share the neural center/flip image function
between training verification and the new augmented predictor. Require a pinned
reference manifest/mode whose validation CSV path agrees with the deployed
policy, verify its raw image-output proof, and hash all reference checkpoints.
Name paired results by the actual reference, keeping the E028 legacy alias only
for E028. Verify all source inputs before writing the success proof.

Twelve affected tests pass, including actual-image trained/reloaded center/TTA/
blend probabilities, both equal/weighted reference modes, mismatched-reference
rejection, sample-ordered CSV export and exact epoch restarts. Full preflight:
71 model tests pass out of72 total; the independently modified notebook's saved
outputs still fail its artifact-source check and are left untouched. Readiness
records that distinction; no full-suite success is claimed. No real E036
accuracy or test-data inference has been measured yet. Restart hashes accept
the uppercase hexadecimal form printed by Windows Get-FileHash.

D-R004 E035 completed: seven views in89.792881 minutes, source/IDs/targets/frozen-prefix and sampled boundary checks pass. Manifest f0d52e40cb9751de5535e8de27088cf915efb1066ea2c8c81145c5e7aceb3c32. E036 started after source/config-hashed readiness passed; no trained gain measured yet.

D-R004 measured completion: E036 selected epoch20 raw; center/TTA958/1066, fixed E047-equal blend968/1066. All fresh image labels match, maximum probability difference5.96e-7; frozen state/source guards pass. Blend corrects17 and regresses17 versus E047, net0; target981 missed. Keep E047 equal968 because the tied deeper blend requires extra center/flip passes. Preserve all outcomes.

## D-S005 - Export the best model after the resumed plan

2026-12-04. All planned experiments completed below981. Export verified E047 equal968/1066 under new S005, preserving S003/S004. Equal E047 beats weighted967 and ties the more expensive E036 blend; no new weight or test-score tuning. CPU4,batch4; exact checked manifest and model/source/data hashes;1340 sample-ordered id,label rows, no fitting or upload. Codex executes the documented final handoff at Spencer request. Inherited validation score is not a new measurement or test accuracy. The proposed final all-labeled-data refit has not been authorized as a new execution step and is not started.

D-S005 completion:1340 checked sample-ordered predictions in submissions/final/E047_equal_S005.csv, SHA256 0fef62b74726cacdec9288635d30020b64306d05a0a3ac8911842a47e6534712. All1364 input hashes and source hashes unchanged; S003/S004 preserved. Export took38.254 wall minutes, with no fitting/upload and no new validation or test measurement. Test labels unavailable. Temporary activity request released. Documented modeling/export complete; no new experiment queued.

## D-F001 - Authorized final refit of E047 on all labeled images

2026-12-04, Spencer explicitly requested all-labeled refitting and a new CSV, keeping S005 unchanged, and requested the same branch. Continue codex/ensemble-convnext-finetuning; preserve current-main and other branch work. F001-E047-all-labeled-v1 refits only the existing five frozen encoders' classifiers on4261+1066=5327 labeled images, using the shared loader and committed IDs. This is a final-fit exception to fitting-only development, not a replacement comparison split. No test data/labels enter fitting. Keep exact selected SVM pipelines/calibration method; rebuild seeded stratified3fold calibration indices locally for all5327. Neural heads are reset with seed42, fixed18/18/25 epochs from source selected checkpoints, AdamW .001/decay.0001/batch128. No epoch selection or new parameter/weight search. Equal probability voting only. Preserve encoders and published preprocessing. Verify E047 cache/checkpoint hashes, sampled actual-image feature parity, classifier serialization, source immutability and S005 bytes. Full-fit artifacts have explicit training scope; no independent validation score, and old holdout diagnostics are not validation. S006-E047-fullfit-v1 creates a separate1340-row sample-ordered submission, no upload. CPU4, batch4. Alternative longer fine-tuning produced only small gains; using25% more labels is plausible but its benefit is unmeasured. Revisit after official evaluation, without tuning on test feedback. Spencer supplied reported S005 test90.796%; Codex implements/executes/tests, no platform verification.

D-F001 measured refit completion: five classifiers fitted on5327 labeled rows in2.0344min. Sampled image/cache checks and all5327-row classifier reloads pass; all five encoder state dictionaries compare exactly with source members. Calibration warnings empty. No independent validation score.76/77 full-suite tests pass; remaining failure is pre-existing saved notebook output, preserved. S005 unchanged. S006 test inference is now active; no model or weight search.

D-F001 recovery: S006 process/controller vanished after two test encoders during runtime replacement, exact termination cause unknown. Failed record retained; no final CSV. S007 fresh-ID recovery uses existing test features only with exact member SHA/classes/IDs, source hashes and eight fresh sampled image checks; recompute probabilities, then run other three encoders. Use a separate hidden detached PowerShell controller so tool session disposal does not end inference. No model/selection change, no fitting, S005 protected.

D-F001 final handoff completed: S007 produced submissions/final/E047_fullfit_S007.csv,1340 unique sample-ordered id,label rows. SHA256409382ea976c535c9425a8c3ff62d032ea76e111dbdd39d7bbf106e9644ea6b0. All5 saved probability arrays exactly reproduce equal-vote CSV. Checkpoint/data/test-image/source hashes unchanged; S005 exactSHA0fef62b74726cacdec9288635d30020b64306d05a0a3ac8911842a47e6534712 preserved.22 labels differ from S005; no inference about improvement. No independent validation or test score and no upload. Recovery tests5/5pass; earlier full suite76model checks pass with unrelated notebook output failure retained. Controller finished and temporary sleep request released. No further experiment queued.
## D-E049 - Compare linear and neural heads on five cached encoders

2026-12-05. E049 tests whether a small neural head finds complementary patterns
within the five E047 features. The matched linear head controls for feature
concatenation. Both use identical per-image block normalization, optimizer and
training limits. One 128-unit hidden layer and dropout limit capacity. Epoch
selection uses inner fitting subsets, with outer fitting folds scored separately.
Use the median selected epoch for training on the 4,261 fitting images and report
paired comparisons on the committed 1,066 validation images. The practical
promotion gate requires at least five additional correct images versus each
validation baseline, two of three outer fold wins and higher aggregate fold
accuracy versus the linear head. This threshold is a decision rule. Validation
has been reused historically. No test images or score enter this experiment.
Reuse the existing task branch as requested and check the same E047 cache hashes.

D-E049 outcome, 2026-12-05. The MLP scored 952/1,066 versus 955 for the matched linear head and 968 for E047. Outer fitting scores totaled 3,824 and 3,817 respectively, with an MLP win, a tie and a loss. Both heads reloaded with exact validation probability agreement. The promotion gate failed. S007 remains the submission. Revisit nonlinear fusion if analysis of recurring errors gives a specific reason to expect useful interactions between encoder features.

## D-A001 - Check recurring E047 errors before training specialists

A001 reproduces E047's 968 correct validation predictions and records fitting-fold error patterns. Of 431 fitting errors, 232 have a correct member and 199 do not. Of 98 validation errors, 51 have a correct member and 47 do not. The best screened pair override gained only four fitting examples. Bookstore/library and auditorium/concert hall recur on both splits. Twelve private fitting images and six preprocessing comparisons show shared visual cues without a repeated cropping failure. A narrow bookstore/library pilot remains a proposal. See experiments/notes/A001-e047-error-audit.md. Spencer requested the audit and Codex performed it.
## D-E050 - Pilot a bookstore/library specialist

E050 tests the recurring pair identified by A001 using one fixed linear logistic
specialist on all five pinned E047 feature blocks. The classes were selected
from fitting-fold recurrence, with the shared validation recurrence already
known. Reuse the saved fitting folds and train on the two true classes within
each fitting partition. Route exactly the pair at the top of the E047 vote and
count all routed rows, even other true classes. Where the specialist reverses
the top two, swap their existing scores to preserve the rest of the distribution.
Compare with unchanged E047 and report folds, net corrections and regressions.
No tuning sweep or model promotion from a small descriptive validation gain.
Continue on the existing task branch at Spencer's request.

D-E050 completed on 2026-12-05. The specialist gained one correct validation example (969/1,066) and lost two across the fitting folds (3,828 versus 3,830). Retain the existing submission. No further pair or weight search was performed. See experiments/notes/E050-bookstore-library-specialist-v1.md.
## D-E051 - Test stronger frozen features for the 95% goal

2026-12-05. E049 and E050 did not show consistent improvements. The next test
uses an independently loaded ImageNet ConvNeXt V2 Large, with 198M parameters
and published 288-pixel test inputs for CPU. Source revision and hashes for
config, card and weights are pinned. The source card documents ImageNet-1k FCMAE
pretraining and 22k then 1k fine-tuning. The smaller input is practical for a
first pass compared with the separate 384-pixel checkpoint. Keep the committed
split, frozen encoder and existing AdamW head setup. Compare like-for-like with
the prior frozen head and compare errors against E047 for possible ensemble value.
S007's 91.293% externally reported test result is the baseline. Official scoring
of a new candidate is needed to establish 95%. No improvement is established yet.

## D-E052 - Predeclare the Large SVM and its ensemble comparison

After E051 completes, E052 reuses the cached features with the best E046 SVM
recipe held fixed. E053 checks a single equal six-member candidate by adding that
SVM to the unchanged E047 vote. Refitting the SVM and its calibration inside each
saved fitting fold gives the comparison an out-of-fold check. Require aggregate
fitting improvement, improvements in at least two of three matching folds and
at least 973 correct shared validation predictions before considering a new
submission. This is an experiment gate, well short of the official 95% goal.
Codex executes for Spencer. Do not sweep model weights using the shared holdout.

## D-F002 - Prepare a six-member final fit if image verification passes

The fixed E053 candidate passed its development gate. After verifying inference
from actual validation images, refit the E052 classifier on all 5,327 permitted
labeled images and reuse the existing final-fit F001 probability arrays from S007.
This reproduces the E053 composition with all-labeled classifiers. Use one sixth
weight per member. Verify provenance and preserve the previous submissions. The
former holdout can no longer assess F002. S008 is a separate local export for
official evaluation, with test accuracy unknown until scored.

D-E051/D-E052 outcome. E051 reached 961, E052 reached 964 and E053 reached 973 of 1,066. E053 gained 28 across three fitting folds with every fold improving. The five-image validation gain passes the predeclared gate, with uncertainty from repeated validation and the small paired gain. Proceed with fresh-image parity before considering a final-fit candidate.

D-F002 verification and refit completed. E052 fresh-image inference matched all validation labels and the E053 composed vote reproduced 973/1,066. F002 fit 5,327 labeled rows, converged without warnings and passed exact serialization parity. S008 is extracting only the new member's test features.

D-F002 complete. S008 was exported and its 1,340 sample-ordered predictions were reproduced from the six saved probability arrays. The benchmark CSV hashes matched and 10 predictions differ from S007. S008 has no official test score yet.

## D-E054 - Try a stronger transformer after the reported test tie

Spencer reports 91.293% for S008, equal to S007. The ten changed predictions
produced no measured test gain. Try ViT Large AugReg at the same 224-pixel size
as the existing ViT Base. The checkpoint's pinned card documents ImageNet-21k
pretraining and ImageNet-1k fine-tuning. The immutable revision and all three
source hashes are in the checkpoint catalog. E054 checks a frozen neural head,
E055 uses a fixed SVM, and E056 tests replacing ViT Base in E047 with equal
weights. This tests stronger features with one predeclared deployment candidate
and no holdout weight search. The fitting and validation gate is recorded in
E056's note. Codex executes for Spencer on the same task branch.

E054 scored 923/1,066, E055 scored 939, and E056 tied E047 at 968. E056 gained
23 on the fitting folds, winning all three. The replacement did not advance.

## D-E057 - Check whether keeping both transformer representations helps

Use all five E047 members plus the two fixed Large SVMs in a seven-way equal
vote. Unlike the E056 replacement, this retains the existing ViT Base signal.
Use E053 six-member predictions as the matched control, and compare the two
rules in the same fitting folds. The gate in the run note was set before this
vote was scored. Shared validation remains a reused development measure.

D-E057 outcome. Seven-member voting gained six fitting predictions across three folds and two validation predictions over the six-member control (975/1,066). The descriptive paired interval spans zero. This missed the promotion gate. Preserve S007/S008 as tied official benchmarks at the reported 91.293%.

## D-E058 - Preserve room layout in the Large encoder features

2026-12-05. Add a fixed 2 by 2 spatial grid after the final frozen ConvNeXt V2
Large feature map. Preserve the native global feature and separately normalize
each region and the global vector before concatenation. The control and the
spatial variant use the same pinned encoder, image transform and fixed calibrated
linear SVM recipe. Extract both with one forward pass per image and check native
pooled features against the original cache before fitting. Report standalone and
six-way replacement votes with matched fitting folds and count how many all-member
validation misses the variant fixes. Keep the original comparison and submission
artifacts. Advance only at 978 or more validation correct, a positive fitting
net and at least two fitting-fold improvements. No test data enters development.
Spencer requested the experiment and Codex implements and executes it.

D-E058 outcome. Both extracted native global blocks exactly matched the stored features. The spatial head scored 958, down from 964 for the matched global SVM. Replacing the global member produced 972/1,066 versus E053's 973, with no shared errors recovered. Fitting vote deltas were -1, 0, 0. The test offered no evidence for promoting this regional pooling rule.

## D-E059 - Evaluate MaxViT XL as a different feature representation

2026-12-05. Spencer requested the MaxViT XL pilot. Test independently sourced
ImageNet-21k MaxViT XL at the published 224 pixels. The original 21,843-class
checkpoint must load strictly before discarding its classifier. Pin weights,
revision, card and config. Benchmark matching actual image batches on CPU and
check memory before extracting on the committed split. E059 uses the frozen
head as a standalone control. E060 applies the fixed E052 linear SVM recipe.
E061 adds E060 to E053's fixed equal vote, including the existing ConvNeXt V2
Large and ViT Base members. Require at least 978 correct on shared validation,
positive fitting net and improvement in at least two fitting folds. Measure
recoveries among shared misses. Preserve the original submissions and source
provenance. Codex executes and verifies the experiment.

## D-F003 - Promote the passing MaxViT XL addition to a final fit

E061 scored 979/1,066 against E053's 973, correcting eight and regressing two.
Fitting-fold net gains were +3, +5, and +11. The fixed gate passed. MaxViT XL
alone recovered six of 40 shared errors, while the equal vote recovered none of
those particular six. Category findings are descriptive and do not change any
weights. Verify E060 from all validation images, reconstruct E061, then refit
the one new classifier on all labeled rows. S009 adds it to the unchanged S008
full-fit composition. Test labels remain unavailable to fitting. Codex runs the
refit and local export for Spencer, and new official scoring is pending.

D-F003 image verification reproduced 979/1,066. The MaxViT XL SVM final refit on 5,327 labeled rows converged without warnings and passed exact reload parity. The children's-room sample contains 16 positives. MaxViT XL alone scored 14, while both votes scored 13. The new equal vote reduced false positives from four to three. No class-specific weight was selected.

D-F003 complete. S009 contains 1,340 verified local predictions. Exact equality of the first six saved member arrays confirms the S008 votes were reused. A separate equal-vote recomputation matched the entire new CSV. It differs from S008 on 15 images.

## D-E062 - Test uncertainty-weighted MaxViT XL voting

2026-12-05. Spencer requested an uncertainty-weighted vote against E061. Use
the difference between the top two calibrated scores in the six-member vote
to decide when to increase MaxViT XL's weight. On fitting predictions, compare
the equal vote against margins of 0.05, 0.10 and 0.20 and MaxViT XL weights of
0.20, 0.25 and 1/3. The other six members retain equal weight, and the vote is
unchanged above the selected margin. Select before evaluating the shared
validation set. A rule must add correct predictions overall and improve at
least two fitting folds. Prefer more net correct predictions, then fewer
changed predictions, then the smaller margin and lower weight. Require at
least three more correct predictions than E061 on shared validation to export.
The gate reflects the cost of promoting a small development-set change and
does not establish statistical significance. Leave class-specific rules and
final-fit comparisons outside this experiment. Reuse S009's cached test votes
for a new local submission only if E062 passes. Codex runs the test for Spencer.

E062 selected a 0.20 margin and 0.20 MaxViT XL weight. The fitting gains
were -1, +2 and +1. Shared validation gained three correct predictions
(five fixed, two regressed), reaching 982/1,066. The gate passed. S010 will
apply the locked rule to verified S009 member probabilities. The small gain
on reused validation warrants an official comparison when available.

S010 completed. The export reproduced S009 before applying the fixed rule.
An independent check matched all 1,340 output labels and verified the sample
order and S009 checksum. The rule increased MaxViT XL's weight on 75 test
rows and changed eight predicted labels. Official S010 accuracy is unknown.

## D-E063 - Use neighbor agreement to resolve close calls

2026-12-05. Spencer reports 91.71% external test accuracy for S010 and
approved a fitting-only search for a neighbor agreement rule. Keep the E062
weighted vote fixed. For its top-two probability gaps of at most 0.025,
0.05, or 0.10, consider swapping the first and second predictions only when
both ConvNeXt V2 Large and MaxViT XL neighborhoods favor the runner-up. Test
at least four of the five closest neighbors or six of the seven, in each
raw L2-normalized encoder feature space with cosine similarity. Use only
fitting references outside each scored fold. The earlier standalone KNN
underperformed, so use neighbors only to settle close decisions. Select by
net correct, then fewer changes, tighter margin, and the smaller neighborhood.
Require a positive net across fitting folds and improvements in at least
two. If no rule qualifies, retain the control. Score the fixed rule once on
the committed validation split with the 4,261 fitting rows as the reference
index. A new local submission requires four extra correct validation examples
over E062. If the gate passes, use the 5,327 labeled rows as the final
reference index and extract test features only for rows meeting the locked
margin. No test labels or reported test accuracy enter the rule selection.
Codex implements and runs this experiment for Spencer.

E063 completed. The best fitting result fixed one example in one fold.
The broadest four-of-five rule fixed two errors and introduced two. No
rule improved two folds, so validation reproduced E062 at 982/1,066 and
S010 remains the current submission. Revisit retrieval if a different
representation gives stronger fitting-fold agreement on close calls.
[Fitting results](../experiments/metrics/E063-dual-encoder-neighbors-v1/selection.json)

## D-E064 - Blend a classifier trained across encoder feature spaces

2026-12-05. Spencer asked to continue improving from S010. E063's agreement
rule affected too few fitting rows. Test whether fitting all labeled examples
jointly in several encoder feature spaces adds useful evidence. Use cached
ConvNeXt V2 Large, MaxViT XL, and the previously screened ViT Large. Keep
E062 fixed as the control. Fit kernel ridge on L2-normalized blocks, with a
linear kernel on the two larger S010 members, and linear and RBF kernels
adding ViT Large. Give blocks equal weight. Use linear alpha 1 and RBF
alpha 0.1, gamma 2 on unit-vector squared distances. Convert the one-hot
regression scores with softmax temperature 0.10. Try blend weights of 0.10,
0.20 and 0.30 on identical fitting folds. Each kernel's labels come only from
the training partition of its fold. Select the rule with the highest net
fitting gain, then fewer changed labels, lower weight and fixed listed
recipe order. Require at least three additional fitting hits over E062,
positive differences in two fitting folds, and at least three additional
correct validation rows for a local export. Save the fitting predictions for
reproduction. If the gate passes, use the locked rule and all labeled rows
for the new classifier and confirm the resulting local CSV against the
sample order and original S010 checksum. Codex runs the experiment for Spencer.

E064 selected the three-block RBF blend at 30%. It gained 12 fitting hits
across all three folds, but validation lost five (one correction, six
regressions), reaching 977/1,066. The gate failed. Preserve S010.

## D-E065 - Try a second image view for close ensemble decisions

2026-12-05. E064's fusion failed the shared validation gate. Test actual
horizontal flips for ConvNeXt V2 Large and MaxViT XL on close votes. Apply
the flip to the transformed crop so crop geometry remains fixed. On rows
where E062's top-two gap is at most 0.05, 0.10, or 0.15, keep the original
E062 routing and member weights but average the original and flipped scores
for MaxViT XL alone or for both large encoders. Train each SVM exclusively
inside its existing fitting partition for fitting-fold predictions. Select
using positive fitting net and gains in at least two folds. Rank by net,
fewer changed predictions, smaller margin, and fewer flipped members.
Only then extract the selected views on shared validation. A local export
requires at least three additional correct validation predictions versus
E062. The older crop experiment was on a different ensemble and motivates
limiting image passes to cases with modest vote margins. Codex runs E065
for Spencer on CPU.

E065 selected both encoders at margin 0.05, with +2 fitting examples. On
19 routed validation rows it introduced two errors and fixed none. The
score was 980/1,066 and no export was promoted. [Metrics](../experiments/metrics/E065-selective-flip-v1/metrics.json)

## D-E066 - Compare constrained global weights and power means

2026-12-05. Spencer asked for continued improvement after S010. Preserve
E062's original MaxViT routing and seven member scores. Compare a shared
zero-sum correction to the seven weights, capped at ±0.05 per member, with
power means using exponents 0.5 and 2 blended into E062 at 0.20 and 0.35.
Fit the weight correction on log loss with L2 penalties 1, 5, and 20.
Train the correction on cached predictions from two fitting folds and score
it on the remaining fold. Constituent predictions remain out of fold, but
the original member fits share training examples across folds, so treat
these results as development diagnostics. Rank by gains, fewest changes
and the fixed grid order. Require positive net and gains in two folds.
Fit the selected weight correction on all fitting OOF predictions if used,
then score the locked candidate on shared validation. Require at least
three more correct validation predictions to export. A passing result uses
only the existing S009 member archive for test inference. Preserve S010.
Codex implements and executes E066 for Spencer.

E066 selected the 20% square-root power mean. It corrected two fitting
examples and made no changes on validation. E062's 982/1,066 stood.

## D-E067 - Fit a single classifier across all seven feature sets

2026-12-05. The E064 RBF model had a strong standalone validation result but
used only three blocks and its blend regressed. E066 also found little room
to improve by moving vote weights. Test whether a classifier using all seven
verified feature sets can use fine-grained features missed by independent
heads. Reuse the fitting OOF votes saved in E066. Average the cosine kernels
with equal block weights and compare linear ridge alpha 1 and RBF gamma 2
with alpha 0.1 or 1. Convert scores using the fixed E064 temperature and
test blend weights 0.15, 0.25 and 0.40. Use the same committed fitting folds
and E062 control. Require at least three fitting gains across at least two
folds, then score one selected rule on shared validation. Require at least
three more correct validation rows to export. When weights are tied prefer
fewer label changes, smaller blend, and listed recipe order. Preserve all
submissions. Codex executes for Spencer.

E067 selected a seven-block RBF blend at 40%. It gained 14 fitting hits but
lost five on shared validation (two fixed, seven regressed). The score was
977/1,066. Preserve S010.

## D-E068 - Benchmark a new CAFormer feature source

2026-12-05. Cached-feature pooling and additional views have yielded no
passing improvement over S010. Benchmark independently sourced CAFormer B36
at its published 224 pixels. The authors report ImageNet-21k pretraining
followed by ImageNet-1k fine-tuning. Use timm's 22k-tagged mirror at revision
7c4e46359747712da85e678a5ed77c1beeeb48a7 and verify the published weight digest
and fetched config and card hashes before strict loading. Compare actual
image batches on CPU before a full frozen feature run and fit a new linear
SVM only after this preflight. Reuse the shared split and do not select the
encoder based on test outcomes. This is a separate checkpoint from the
stopped architecture screen. Codex runs the experiment for Spencer.

The pinned source loaded strictly. Sixteen fitting images at batch four and
four CPU threads took 3.25 seconds after warmup, with 12.97 GiB available.
Use these settings for E068. Estimated full-split extraction is 18 minutes.

## D-E069 - Test shrunk class-specific voting weights

While E068 is prepared, use E066's verified seven-member OOF scores to check
whether consistent class-specific strengths remain after global weights tied
the baseline. Fit zero-sum weight corrections per class by minimizing
balanced Brier loss with ridge penalties 0.001, 0.003, 0.01. Balance the positive
and negative row groups, then scale each class correction if its largest
absolute coefficient exceeds 0.05. Preserve E062's routing and normalize each
row after applying the corrections. Estimate in two fitting folds and score
the remaining fold, requiring at least three aggregate fitting gains and
positive gains in two folds. Use one locked candidate on shared validation,
with a three-example promotion gate. Reuse only the cached S009 arrays for
any export. Codex implements and executes E069 for Spencer.

E069 found no fitting candidate meeting the gate. Shared validation
reproduced 982/1,066. Keep S010.

## D-E070 - Measure CAFormer as a complementary vote

2026-12-05. After E068, fit the same one-setting standardized, L2-normalized
calibrated linear SVM used for the previous large frozen encoders. Score the
new member on the verified fitting folds. Use E062's fixed, verified scores
as control. Try adding CAFormer at weights 0.10, 0.20, 0.30 on all rows or
only when E062's top-two gap is at most 0.15. Also try replacing either of
the two most error-prone members among the first six, determined only using
fitting OOF accuracy. Retain the original E062 routing in replacements. Rank
by fitting gains, fewer changed labels, lower weight, then listed order.
Require positive fitting net and gains in at least two folds. Promote only
if the single locked rule adds at least three validation hits over E062.
If promoted, verify actual-image probabilities and fit the new fixed SVM
on all 5,327 labeled records. Use the existing members' cached S009 outputs
for test scoring and preserve S010's CSV. Codex executes for Spencer.

## D-E072 - Learn a restrained top-two correction for close calls

While E068 extracts CPU features, test a low-capacity binary residual model
on the seven existing vote arrays. Use the E062 log odds as a fixed offset
and regress the probability that the runner-up is correct from each member's
log-odds residual and a shared intercept. Limit input log-odds residuals to
±3 and fit on rows with E062 gap at most 0.30 containing the true class among
the top two. Fit on two fitting folds and test on the held-out fold. Test L2
penalties 0.05, 0.20 and 1.0 and routing gaps 0.05, 0.10 and 0.15. Apply to
all routed rows when scoring, including those where neither class is right.
Select by fitting gain and fewer changes, then tighter margin and stronger
penalty. Require positive gains in two folds and at least three extra
validation correct to export. Reuse the existing test member cache if
promoted. Codex executes this separate experiment for Spencer.

E072 selected margin 0.15 and penalty 0.05, improving fitting by five.
It scored 975/1,066 on validation (one fixed, eight regressed). No export.

E068's frozen CAFormer head reached 952/1,066 and E070's SVM reached
954/1,066. E071 selected replacement of member index 3 on fitting evidence
(+9), then lost nine validation hits (two fixed, eleven regressed), scoring
973/1,066. The gate failed and S010 remains the current submission.

## D-E073 - Add off-center room context on a small set of close votes

2026-12-05. The earlier horizontal flip kept all image content fixed. Test
whether the room edges add useful evidence to E062's close decisions. Use
the same ConvNeXt V2 Large and MaxViT XL encoders with fixed low and high
long-axis crop positions, retaining original resizing and normalization.
At E062 gap at most 0.05 or 0.10, keep the original routing and average
center and the mean of the two extra views. Compare MaxViT only against
both members. Select by fitting gains across existing folds, with the same
tie-break and shared validation gate as E065. The older broad crop attempt
tied a different ensemble. E073 tests selective use on the two current large
members. Codex executes for Spencer.

## D-E074 - Check one-member removal on the current vote

While E073 extracts features, check whether a redundant prior member weakens
the current composition. Score six candidates, removing exactly one of the
first six members. Hold the E062 MaxViT weight and routing fixed and divide
the remaining share equally among the other five. Select with E066's fitting
archive, requiring at least three fitting hits and gains in two folds. Rank
by gains, then fewer prediction changes and original model order. Score
only the selected candidate on shared validation, with the usual three-hit
export gate. Codex runs E074 for Spencer.

The best E074 removal gained one fitting hit in aggregate. No rule qualified
and shared validation reproduced E062 at 982/1,066.

## D-E075 - Test a specialist for auditorium, concert hall, and movie theater

The E062 fitting-only error audit found 382 misses, with the true class
second in 265. Auditorium versus concert hall recurred 13 times and
auditorium versus movie theater 10 times among those errors. Both pairs
appeared in all three folds. Test a single three-class specialist trained
only on labeled rows in those classes, with the normalized ConvNeXt V2
Large, MaxViT XL and ViT Large caches, fixed L2 logistic regression C=1.
Route predictions whose E062 top two are both in the three-class group.
Keep their total group probability unchanged while blending the conditional
distribution at 25%, 50% or 75%, either for all routed rows or those with
an E062 margin up to 0.20. Score all routed rows, including other true
classes. Select by fitting net, fewer changes, tighter margin, smaller
weight. Require at least three aggregate fitting gains, gains in two folds,
and at least three more correct on validation for a local export. If the gate
passes, train the fixed specialist on the full labeled group and apply it
only to routed rows in the verified S010 probability cache. Codex runs this
comparison for Spencer while E073 extracts features.

E075 selected the 75% conditional venue blend. It fixed five fitting
errors (+1, +3, +1) and one shared-validation error, with no regressions
on either set. The result is 983/1,066, a one-row improvement over E062.
It did not clear the three-row export gate.

## D-E076 - Combine specialists for disjoint confusion groups

2026-12-05. Retain the fixed E075 venue rule as a component. The same
fitting-only audit identified bookstore/library, bakery/deli/grocery store,
classroom/kindergarten, and bar/restaurant as recurring pairs or triplets
with errors in all three folds. Test those disjoint groups with the E075
feature and logistic recipe. For each new group test weights 0.50 and 0.75
and gaps 0.20 or unrestricted. Use only rules with a net of at least two
additional fitting hits across two folds, choosing by net, fewer changes,
smaller margin and smaller weight. Route by the original E062 scores so
the disjoint groups cannot trigger one another. Validate the completed
composition once and require at least three extra correct versus E062 to
export. If promoted, fit the fixed group heads on all labeled records and
extract the three new feature blocks only for test rows routed by the locked
rules. Codex runs this comparison for Spencer.

No additional E076 group passed fitting selection. The composition reduced
to E075 and reproduced 983/1,066 with one fix and no regressions.

## D-E077 - Try pair-specific venue decisions

The E075 gains were consistent but small. Fit one binary logistic model for
each pair of the three venue labels using the same three encoder blocks,
fixed C=1 and the same fitting folds. For E062 top-two venue rows, keep the
top pair's total probability and combine its conditional scores with the
matched binary model at 50%, 75%, or 100%. On other rows preserve E062.
Require the pair-specific rule to add at least two fitting hits versus the
fixed E075 venue rule and gains in at least two folds. If it qualifies,
select using the same tie-break and evaluate once against E062 on shared
validation. Require three extra correct predictions versus E062 for
promotion. Codex executes the comparison for Spencer.

E077's 75% blend added three fitting hits over E075, with gains in two folds.
It matched E075 at 983/1,066 and had one fix and zero regressions versus E062.
E073's selective off-center views scored 980/1,066 after +4 fitting hits.

## D-S011 - Prepare a comparison submission for the improved venue rule

2026-12-05. E077 improved shared validation by one image and missed the
three-hit promotion gate. Spencer asked to continue until a better result
was found. Export the fixed E077 rule as a separate test comparison, with
the modest gain disclosed and S010 kept as the official benchmark. E077
matched E075 on validation and had three more fitting hits. Refit only its
three binary heads on the corresponding course-labeled examples, verify a
small image replay against cached center features, and score only test
rows routed by the original verified S010 vote. Keep the threshold and
conditional mixture fixed. The official S011 score is unknown. Codex
prepares the local comparison for Spencer.

S011 completed. It applies the rule to 54 routed test rows and changes four
labels relative to S010. The specialist fitting set contains 242 labeled
venue examples. Six actual validation images matched cached encoder features
within 8.59e-6. An independent verification checked all 1,340 output labels in
sample order and both CSV checksums. The official S011 result is pending.
[Export verification](../experiments/metrics/S011-venue-pair-comparison-v1/verification.json)

## D-E078 - Benchmark a new Swin Large feature source

2026-12-05. Spencer asked to keep improving. Test the original authors'
Swin Large at 224 pixels trained on ImageNet-22k and fine-tuned on
ImageNet-1k. Use the exact timm revision e05e58ff5362edd212120dffaff3206a633c5534
and match the weight digest, config, and model card. This is a new Swin V1
checkpoint outside the paused screen. Verify the actual image forward path
and CPU cost before the full run. Reuse the committed split. E079 uses the
existing fixed calibrated-SVM recipe and E080 checks an additional vote or
replacement using the same fitting-only rule search as E071. Require a
positive fitting net, gains in at least two folds, and at least three more
validation hits over E062 for export. S010 is the confirmed test benchmark
and S011 remains a pending separate comparison. Codex executes for Spencer.

The initial strict-load preflight found saved attention masks and position
indices that the installed timm release regenerates. Use its official
Swin filter and verify it removes only those derived buffers and leaves
every other tensor unmodified before strict loading. Retry the preflight
before reserving the frozen training run.

The converted checkpoint passed the actual-image benchmark. Sixteen images
took 5.37 seconds at batch four, with 13.97 GiB available. Full-split
extraction was projected at about 30 minutes before running E078.

E078 and E079 both scored 949/1,066. The fitting-selected E080 Swin blend
used 20% Swin weight and gained three fitting hits, but shared validation
scored 981/1,066, below E062 and E077. Swin got one of the 34 errors shared
by E062 and all seven individual members right. No export was promoted.

## D-E081 - Test focused non-venue pair specialists

The fitting-only E062 audit found recurring bookstore/library, bakery/deli,
deli/grocery store, classroom/kindergarten, bar/restaurant, and airport/subway
confusions. The earlier group models skipped those groups. Try exact top-two
pair routing and fixed 75% conditional blending, using the E077 feature
blocks and the same binary logistic recipe. Fit inside the existing training
folds. Retain a pair only if it adds at least two fitting hits and improves
two folds. Preserve the fixed E077 venue rule and require the disjoint
non-venue changes to add at least two shared-validation hits versus E077 for
export. Score all routed rows. Codex executes for Spencer.

E081 found no fitting-qualified new pairs. It reproduced E077 exactly on
shared validation, including all predicted labels.

## D-E082 - Require agreement between two joint feature classifiers

While Swin Large extracts features, test whether both E064 and E067 kernel
classifiers agreeing on the E062 runner-up can resolve ambiguous decisions.
Use their fitting-selected RBF recipes and the archived out-of-fold votes.
Require both kernels' top class to be the E062 runner-up and both conditional
probabilities for that runner-up within the top pair to meet 0.55 or 0.65.
Compare E062 margin limits 0.05, 0.10 and 0.20. Require at least three net
correct across fitting folds and gains in two folds, selecting by net, fewer
changes, tighter margin and stronger support. Score one fixed rule on the
shared split. A local export requires three extra hits versus E062. Unlike
the earlier broad blends, preserve the existing vote unless both kernels
strongly support the same correction. Codex runs the comparison for Spencer.

E082 selected a 0.20 margin with 0.55 supporting probability. It gained
15 fitting hits across all three folds but lost six validation hits (two
fixed and eight regressed), scoring 976/1,066. No export was promoted.

## D-E083 - Keep the full frame for unusually wide or tall images

The fitting-only E062 audit found 14 errors among 119 images with aspect
ratio at least 1.60 (11.76%), versus 103 among 1,381 near-square images
(7.46%). These descriptive rates could reflect class mix. E073's edge crops
still discarded part of each image. Test a single full-frame resize into
the published model input dimensions, keeping interpolation and normalization
fixed. The additional view may distort proportions. Use it only at original
aspect ratios of at least 1.60. Average center and full-frame probabilities
for MaxViT XL alone or for both large models, keeping original E062 routing.
Select on the same fitting folds and require positive fitting net and gains
in two folds, followed by three extra validation correct to export. Codex
runs this comparison for Spencer while Swin extracts features.

E083 found no fitting gain on the 119 wide or tall images. MaxViT-only
averaging changed zero labels, and two-member averaging changed one label
incorrectly. E062 was retained.

## D-E084 - Check Swin and CAFormer on non-venue close calls

2026-12-05. Compare two newer independent feature sources as complementary
evidence while retaining the E077 venue decisions. Use their fold-held SVM
scores outside E062 venue-pair routes. At E062 gaps up to 0.10 or 0.20, test
the mean of their scores at 15% or 25%, or swap to the runner-up if it is
the top class of both new heads and holds at least 55% of each head's
probability within the leading pair. Require at least three fitting gains
and gains in two folds. Rank by net, fewer changes, tighter margin, and
listed order. Lock one rule for shared validation and require two more
correct than E077 before export. Codex runs the comparison for Spencer.

E084 selected the 15% blend at margin 0.10. It improved fitting by nine
but lost one shared-validation hit versus E077 (one fixed, two regressed).
No export was promoted.

## D-E085 - Add a higher-resolution view for eligible close calls

2026-12-05. Test whether inference at 384 pixels preserves small scene
details better than the existing 288-pixel ConvNeXt V2 Large input. Use its
same weights, original center-crop geometry, interpolation, and
normalization. Exclude E077 venue routes. Evaluate only original image short
edges of at least 384 pixels with an E062 top-two gap at most 0.05 or 0.15.
Blend the higher-resolution ConvNeXt scores into that member at 25% or 50%,
preserving its original ensemble weight and E062 routing. Use the same
fitting folds, requiring at least three corrected fitting examples in net
and positive gains in two folds. Select by net, then fewer changed labels,
smaller margin and lower blend. Score one fixed rule on shared validation
and require two additional hits over E077 to export. Codex runs this
comparison for Spencer.

E085 extracted 37 higher-resolution fitting views. None of the four
settings changed a fitting label. The control reproduced E077 at
983/1,066 and S011 remains the pending comparison.

## D-E086 - Test class-specific feature distributions on close calls

2026-12-05. Spencer requested continued improvement. Previous attempts
mostly combined individual classifier scores or used a shared similarity
kernel. Test whether classes have distinct patterns of variation in the
joint ConvNeXt V2 Large, MaxViT XL, ViT Large, CAFormer and Swin features.
Use equal L2-normalized blocks, fit PCA within each existing fitting fold,
and compare 48 and 96 dimensions. Estimate pooled within-class covariance
with five percent isotropic shrinkage, then add 10% or 40% of each class's
own covariance. Use equal class priors and a fixed log-likelihood temperature
of four. Blend the resulting probabilities at 15% or 30% on E062 gaps of
at most 0.20, outside E077 venue routes. Require at least three net fitting
hits and gains in two folds, choosing by net, fewer changes and listed order.
Score only the locked rule on shared validation, with a two-hit gain over
E077 required for export. Codex implements and runs this comparison for
Spencer.

E086 selected 48 dimensions, 40% class covariance and a 30% vote. It
gained 14 fitting hits and lost five validation hits, scoring 978/1,066.
No export was promoted.

## D-E087 - Test ImageNet-only self-supervised DINO features

2026-12-05. Existing supervised feature sources and new pooling rules have
struggled to add consistent corrections. Benchmark the original DINO
ViT-S/8, trained self-supervised on ImageNet-1k, at published 224 pixels.
Pin the timm mirror at revision 35030b73013bb9fcbf66a5b542b96a7e2fd9ec9e and
verify its model card, configuration and weights. Use the four final
normalized class tokens and the mean of the final patch tokens as a local
scene feature variant, yielding 1,920 values. Strictly load the original
headless weights. Verify actual-image features and offline reload before
full extraction. E088 fits the existing fixed calibrated-SVM recipe. E089
tests fitting-selected addition or replacement against E062, checks E077
separately, and requires the same three-hit validation gain as E080 to
export. Codex executes for Spencer.

The DINO preflight passed strict loading, image feature extraction, and
exact offline reload parity. Sixteen timed images took 3.10 seconds at
four CPU threads, projecting about 17 minutes for the shared image split.

E087 and E088 scored 851/1,066 and 863/1,066 respectively. E089 selected
replacement of member index 3 and gained four fitting hits, but scored
978/1,066, five below E077. DINO independently corrected one of the 34
errors shared by the seven voters and their aggregate.

## D-E090 - Test bagging for the class-distribution classifier

The E086 fitting gains differed sharply by fold (+15, -4, +3). Test whether
averaging over stratified subsets improves stability. Freeze its fitting-
selected 48 dimensions, 40% class covariance, and temperature of four.
Average the probabilities of three 80% stratified subsamples. Fit the PCA
and covariance separately inside each subsample. All subsamples must come
only from the existing outer fitting partition. Try a 15% or 30% blend on
non-venue E062 gaps up to 0.15. Require at least three net fitting hits
and gains in two folds, then score one fixed recipe against E077 on shared
validation. Require at least two additional validation hits to export.
Codex runs the comparison for Spencer.

E090 selected the 15% blend and gained 11 fitting hits (+9, -1, +3).
It scored 979/1,066 in validation (three fixed, seven regressed), four
below E077. No export was promoted.

## D-E091 - Select features by fitting-class separation

2026-12-05. PCA emphasizes total feature variation, which may include
lighting or decor shared across room categories. Test fixed supervised
feature selection using the same five frozen blocks. Within each fitting
partition rank channels by between-class versus within-class variation.
Standardize the selected channels from fitting statistics and use multiclass
ridge regression on the one-hot targets. Compare 512 or 1,024 channels and
ridge penalties 0.5 or 2. Use temperature 0.10 and blend at 15% or 30% on
non-venue E062 top-two gaps up to 0.20. Require three net fitting hits with
gains in two folds and at least two extra shared-validation hits versus
E077 to export. Select by net, fewer changes, then listed order. Codex runs
this comparison for Spencer.

E091 selected 1,024 features, ridge penalty 0.5 and a 15% blend. It gained
five fitting hits but lost five shared-validation hits, scoring 978/1,066.
No export was promoted.

## D-E092 - Let venue pairs use a closely ranked third label

Test a narrow extension of the fixed E077 venue rule. Preserve its original
top-two decisions. On other rows, route only if exactly two of the E062
top three labels are venues and the third probability is within 0.10 or
0.20 of the leader. Keep all remaining probabilities unchanged and apply
the same 75% conditional pair blend to those two venue labels. Estimate
fitting gains from the existing held-out pair models and require positive
gains in two folds and at least two net correct. Choose by net, fewer
changes, and the smaller margin. Score only a qualified extension against
E077, requiring two additional correct predictions to export. Codex runs
this comparison for Spencer.

E092 did not select an extension on the fitting folds. It reproduced the
983/1,066 E077 control without changes.

## D-E093 - Preserve venue decisions when evaluating DINO

If E089 selects a DINO rule, test that exact rule outside E062 venue routes,
retaining the E077 decisions on those routes. Recheck the fixed rule after
masking on the stored fitting folds. Require a positive fitting net and
gains in at least two folds before applying it to shared validation.
Require at least two extra correct predictions over E077 to export. Do not
search additional DINO weights after E089 validation. Codex executes this
dependent comparison for Spencer if its fitting evidence qualifies.

Spencer subsequently reported that S011 tied S010 at 91.71% on the official
test. Preserve both submissions. This report does not change the DINO
selection or promotion rules already set for E089 and E093.
[Reported result](../experiments/metrics/S011-venue-pair-comparison-v1/reported_test_result.json)

E093 retained the existing venue decisions and scored 979/1,066, four
below E077. The fixed DINO rule gained six fitting hits after the mask.
No DINO export was promoted.

## D-E094 - Retune the two strongest existing frozen-feature SVMs

2026-12-05. The E052 ConvNeXt V2 Large and E060 MaxViT XL heads both used
the same fixed C=1, with standardize-and-L2 scaling and local sigmoid
calibration. Test C=0.25 and C=4 independently for each head while keeping
the feature space, scaling, folds, and calibration unchanged. Replace at
most one head and retain the existing E062 per-row weights and all E077
venue decisions. Measure new probabilities only on fold-held rows during
selection. Require at least three net fitting hits and gains in at least
two folds. Break ties by fewer prediction changes and listed order.
Evaluate one fixed replacement on shared validation, requiring at least
two extra hits over E077 to export. This is a model-setting comparison
on the shared split. Codex executes for Spencer.

All four alternatives lost fitting hits versus C=1. ConvNeXt lost five
and three at C=0.25 and C=4. MaxViT lost three and eight. No alternative
qualified and validation reproduced E077 at 983/1,066.

## D-E095 - Add spatial evidence to exact non-venue pair specialists

2026-12-05. E081's global features did not resolve the six repeated non-venue
confusions consistently. Reuse the E058 four-region ConvNeXt V2 Large
features as one additional normalized block beside the original three
global blocks. Verify E058's cached global slice against the pinned original
cache and keep the E077 venue heads and routing fixed. Apply E081's same six
exact top-two pair routes and fixed 75% conditional mixture. Require each
new pair to gain two fitting examples in net with gains in at least two
folds, and require the final composition to add at least two correct over
E077 on shared validation before export. Codex runs the comparison for
Spencer.

No E095 pair qualified based on the fitting folds. Validation reproduced
E077 at 983/1,066 with identical labels.

## D-E096 - Adapt the final ConvNeXt block for recurring confusions

2026-12-05. Spencer requested the best experiment feasible within one hour.
New frozen sources and regularization changes have yielded no improvement.
Starting from the verified unchanged E051 ConvNeXt V2 Large encoder, cache
activations before its last block using the published 288-pixel transform.
Restrict supervised adaptation to the 16 labels in the nine non-venue pairs
with at least six recoverable E062 fitting misses and a miss in every fold.
Use only the nine exact top-two routes on evaluation, and score every routed
image even if its true label is outside those pairs. Keep the existing E077
venue rule. Train a new head independently inside each fitting partition
with 20 cached-feature warmup epochs. Compare the frozen head to the same
head after five epochs updating only the last block and the head. Use 85%
group-conditional cross-entropy and 15% full specialist cross-entropy;
disconnected groups are determined by the fixed pair list. Use AdamW,
1e-5 block and 2e-4 head learning rates, weight decay 0.01 and batch 12.
Try conditional blends of 0.50 and 0.75. Require three net fitting gains
and improvement in two folds, then score the selected recipe once against
E077 with a two-hit validation gain required for export. Reserve final
minutes for verification. The benchmark matched normal image logits and
measured 0.36 seconds per batch for the training step at eight threads.
Codex implements and runs the experiment for Spencer.

E096 cached 1,030 fitting rows and trained on the 1,024 labeled specialist
rows inside the existing folds. The best frozen control gained two fitting
hits and the best adapted variant gained one. No rule qualified. The
unchanged E077 validation control reproduced 983/1,066.

## D-E097 - Add within-group mixup during the same block adaptation

2026-12-05. If time remains after E096, reuse its aligned fitting cache and
the same pair routes. Test one change to the fixed five-epoch recipe. Mix
activations within the same confusion group using a beta(0.4, 0.4) coefficient
per batch, and weight the two original specialist losses with that same
coefficient. Leave the frozen head warmup unchanged. Compare the two fixed
conditional blend weights on fitting folds and use the same promotion gate.
This tests regularization of the image-adapted block, without new source data
or image extraction. Codex runs this variant for Spencer within the hour.

E097 selected the 50% mixup specialist blend with fitting gains of +5, +2,
and -1. It scored 981/1,066 on shared validation, correcting four errors
and introducing six. No export was promoted.

## D-E098 - Try a broader last-block adaptation if the targeted runs fail

2026-12-05. If neither targeted adaptation passes and at least 24 minutes
remain, test a broader fixed ConvNeXt last-block update. Use 40 fitting
rows per class with a fixed seed, reusing E096's cache for its labeled rows
where available. Warm a 67-way head for 20 epochs on all E051 fitting
features. Adapt its last block and head for three epochs on the stratified
activation sample. Use beta(0.4, 0.4) mixup and a 25% frozen-head target
contribution to limit drift. Keep the original preprocessing and E077 venue
decisions. On non-venue validation gaps at most 0.25, combine half of the
original ConvNeXt member weight with the adapted head and leave the other
half with its original SVM. Use the matched frozen head only as a control.
Score the fixed rule once, comparing against E077 and the matched frozen
head. Require two extra validation hits over E077 and improvement over the
matched frozen blend for export. No additional image training uses validation
labels. Codex implements and executes this fallback within the hour.

## D-S012 - Conditional export within the one-hour budget

If a last-block candidate passes its locked validation criteria, select the
highest validation count and use fewer paired regressions as the tie-break.
Export only the selected checkpoint as a separate CSV, retaining both
reported 91.71% submissions. Use the same trained fitting checkpoint for
inference. Replay saved model scores on routed validation rows, infer only
new test routes, and verify all 1,340 predictions against the sample order.
The official score remains unknown until scored. Codex executes if qualified.

# Upstream experiment history

## D-E016 — GPU handoff for augmented ConvNeXt adaptation

- Date: 2026-12-02. Jason requested a substantive accuracy push, then asked for
  code/docs on GitHub so a teammate can use a possible NVIDIA laptop. Full CUDA
  training remains planned; local smoke/testing is not evidence of an accuracy gain.
- Both conditions start independently from the same pinned E013 ConvNeXt-Base
  parent. Control trains only its scene head; default treatment adapts all encoder
  and head parameters. A separately identified last-stage variant is available
  for smaller GPUs/Mac. No shared-prefix shortcut is used for full adaptation.
- Five epochs, effective batch 32 via microbatch 8/accumulation 4, seed42, moderate
  random crops/flips/color jitter, smoothing 0.1, AdamW, head LR 1e-4 and backbone
  LR 2e-5, gradient clip 1, cosine LR decay. See config/note for exact settings.
- Per-ID/epoch CPU seeds and saved input/order digests make the conditions see
  identical augmented images despite different model RNG. Validation uses the
  parent's unchanged deterministic policy and fp32. CUDA training optionally uses
  fp16 autocast/GradScaler; overflows are skipped/logged, not mistaken for updates.
- Why: frozen model scaling and equal averaging did not improve measured accuracy;
  regularized feature adaptation is still untested on ConvNeXt. Keep parent if
  neither condition improves. Do not promise 92%, extend epochs or grid-search
  after seeing scores. Fresh-split confirmation and all-data refits remain separate.
- Pin parent weights; provide private-transfer and explicit new-parent rebuild
  instructions because GitHub does not hold trained weights. Every source override
  must include its path, checksum and run ID. Never relabel a rebuilt parent E013.
- Save best weights during training, actual provenance/env, matched-input hashes,
  complete state checks, histories and validation probabilities. Independent
  verification reloads saved weights on actual validation images. New smoke IDs
  use 16+16 diagnostic rows, never enter the accuracy registry and claim no gain.
- Teammate owns actual GPU execution/results. Codex implements/smoke-tests the
  handoff, with CUDA/AMP explicitly unverified until run on NVIDIA hardware.

### Reported public score correction — S002

Jason reports S002 public Kaggle score **0.88805 (88.805%)** on 2026-12-02,
correcting an earlier rounded 88.84% statement. The local score remains 947/1066
(88.8368%). Both measure accuracy on different examples; identical rounding would
not imply a shared split. Submission ID/timestamp and the web result have not
been independently verified. Opponent 92% is user-reported, not our model's score.


### D-E016 local handoff verification

On 2026-12-02, both MPS diagnostic conditions completed real-image forward/backward,
checkpoint saving and exact label reload on 16 validation rows. Input digests match;
head-control preserves 342 encoder tensors. 24 tests pass. Source 44dea27, clean at
smoke launch. No CUDA execution, five-epoch accuracy measurement, new registry
row or test inference occurred. Full GPU results await teammate execution.


## D-MODEL-SHARE — Install the exact S002 model with one command

- Date: 2026-12-03. Jason requested a much simpler way for teammates to get the
  same trained ConvNeXt. Continue the existing GPU handoff PR so its prerequisites
  and launch instructions remain together.
- Bundle the immutable E013/S002 checkpoint with a small manifest/instructions
  under ignored outputs/team-share/. Share the file privately within the team;
  do not change repository visibility or upload weights into the public repo.
- Teammates run scripts/convnext_model.py install. It finds the known Downloads
  file or accepts an explicit ZIP/raw checkpoint path, verifies pinned size and
  SHA256, and installs at the path already configured for fine-tuning.
- Use only Python's standard library for installation. Do not load model pickle
  content during installation, retrain, download replacement pretrained weights,
  or silently overwrite another existing checkpoint. Packaging/installing creates
  no training result, validation measurement or submission.
- Alternatives: manual paths/checksums and rebuilding the parent were more work
  and a rebuild would not guarantee identical weights. Keep rebuild instructions
  as a secondary fallback; make the exact-byte install the main path.
- Verify bundle roundtrip, corrupted/mismatched inputs, unchanged existing files,
  and actual installed-model loading. Record the prepared bundle's hash/location.


### D-MODEL-SHARE outcome — 2026-12-03

Prepared outputs/team-share/convnext_S002.zip (350,659,367 bytes). ZIP SHA256:
`79b5c1ea8a42c7e5f94b601756fbf853190f06734ead954891aeecbfb45d7121`.
Installing the real bundle into a separate directory reproduced the exact pinned
checkpoint bytes. The installed model loaded without weight downloads, retained
87,635,139 parameters/67 classes, and matched source predictions on two validation
images. All 27 unit tests pass; automatic Downloads discovery is also tested.
Existing different model files are preserved and invalid ZIPs leave no checkpoint.
No training result, accuracy measurement or Kaggle submission was added.
The ZIP remains local/ignored for Jason to share privately; code/docs are pushed
through the existing handoff PR. Evidence: experiments/metrics/S002-model-share-v1/.


## D-E017-E019 — Frozen augmented features and fixed ten-view inference

- Date: 2026-12-03. Jason authorized continued local accuracy work. E016 GPU
  training remains a separate handoff; do not claim a CUDA/full adaptation result.
- Fixed factorial: fresh original-view control, augmented-feature head, original
  head with ten-view inference, augmented head with ten-view inference. Predeclare
  all four outcomes; retain negatives. No post-hoc weighting/calibration/view grid.
- Freeze/pin the E013 ImageNet encoder and cache. Reuse split/class mapping and
  validate cached IDs/labels. Train original control and treatment heads from
  the same seed with the same 30-epoch recipe and optimizer-step count. Pool one
  original and two seeded augmented views, sampling one/image/epoch for treatment.
- Why: improve spatial/lighting robustness cheaply on Mac without overlapping
  teammate full-network adaptation. Validation feature computation is never fitting.
- Ten-view policy: resize shorter edge 320, five 288 crops plus flips, bicubic;
  average softmax probabilities. Shared frozen-encoder passes let both heads use
  the same validation cache. Save recipes for reproducible inference, with the
  actual compute cost acknowledged. No test inference/upload is authorized here.
- Evidence: exact control tensor/prediction reproduction, encoder digests,
  source/cache hashes, saved checkpoints/recipes, paired outcomes and reload/image
  checks. If any candidate adds at least 5 correct images, confirmation seed 1337
  is fixed now: rebuild heads with fitting IDs only and lock selected epoch counts
  from this comparison. This is confirmation after selection, not an untouched test.


## D-E020 — Conditional fresh-head confirmation

Predeclared before treatment scores: eligibility +5 original-validation correct
images, candidate selected by accuracy, lower inference cost then original head.
New stratified seed 1337/fraction 0.2 split stays under ignored outputs, with class/ID
checks through the shared loader. Fit new heads with fixed epoch counts from the
original comparison (baseline 9, augmented count locked from E017). No validation
epoch/seed/weight search. Frozen ImageNet features can be reused; fitted heads
cannot. Record confirmation as selected-data confirmation, not a new final test.
See E020 note and src.confirm_views for the exact conditional procedure.


## D-E021 — ImageNet-only ConvNeXt V2 representation screen

- Date: 2026-12-03. Predeclare one frozen ConvNeXt V2 Base checkpoint before
  ten-view scores are known. FCMAE pretraining uses ImageNet-1k, followed by
  ImageNet-22k/1k adaptation; pin the exact author weights/revision/source files.
- Use the published 384 full-image squash policy and serialize it faithfully.
  This changes representation, objective and input handling together, not one
  isolated factor. Use the same 30-epoch head recipe and committed split as E013.
- Why: test an alternative ImageNet representation after regularization/scaling
  did not establish an improvement. No external scene data or prohibited models.
- Preserve source license/source hashes, frozen encoder digest, full-image reload
  parity and paired outcomes. No new weight grid, TTA, epochs or V2 ensemble in
  this run. Any confirmation is a new declared comparison, not an E020 extension.


### D-E017–E019 outcome

Original control 947/1066, augmented head 944, original-head ten-view 948,
augmented-head ten-view 957 (89.77%). The +10-image interaction gain is provisional;
its descriptive paired uncertainty still spans zero after repeated selection.
Run the already-predeclared seed 1337 fresh-head confirmation with locked epochs:
original 9, augmented 17. All encoders unchanged, control tensors exactly reproduced,
saved-head cache parity passed; augmented single-view full-image reload and 16-image
independent checks per ten-view recipe passed. No test inference/upload occurred.


## D-E022 and D-S003 — confirmation and locked final-data refit

Before E021 scores are known, lock V2 confirmation to the existing seed 1337
assignment and fresh source-selected epoch count, eligible only at +5 original
validation correct images. Reuse the already-fresh 9-epoch baseline for comparison;
this is reuse of a confirmation assignment, not an independent new test.

For the next submission candidate, prefer the highest original-split point estimate
that also improves directionally on the fresh-head confirmation, tie-breaking
fewer views then original head. Otherwise conservatively refit the original E013
recipe. Keep all validation models separate. Refit only the head, fresh seed 42,
on all 5,327 provided labels with the original-selected epoch count. No final
validation remains and no historical score becomes a new refit score.

Prepare automated candidate predictions only after selection/refit, with exact
weights/CSV/source checksums and reproducible inference. This is a separate S003
step; no manual test labeling, test fitting, leaderboard tuning or Kaggle upload.
Retain S002 and its private bundle unchanged for teammates. See the E022/S003 notes.


### D-E020 outcome — directional gain repeated, uncertainty remains

Fresh baseline 939/1066 versus augmented+ten-view 945/1066 (+6 images), with fixed
9/17 epochs. Shared-loader split checks, fresh heads, encoder/cache/reload and
16-image spot checks passed. The paired interval still spans zero; do not claim
statistical proof or an independent held-out final test. Preserve the view recipe
as a provisional candidate; E021/E022 remain separate predeclared comparisons.


### D-E021 outcome

Frozen ConvNeXt V2 Base 384 squash reached 964/1066 (90.4315%), versus
947 for E013 and 957 for the augmented ten-view candidate. Selected epoch 27,
frozen encoder unchanged, independent full-image saved-model reproduction
passed for all validation rows. Proceed with the predeclared fixed-27-epoch
E022 confirmation before selecting an all-data S003 refit. No test score claim.


### D-E022 / D-S003 selection outcome

V2 confirmation: 944/1066 versus baseline 939, fixed 27 epochs. The +5-image
directional gain is uncertain; its descriptive paired interval includes zero.
All actual-image saved-model predictions reproduced. Both V2 and views satisfy
the locked eligibility rule; choose V2 because 964 original-fold correct exceeds
957. Refit a fresh V2 head for 27 epochs on all 5327 provided labels. No remaining
validation score exists for that refit, and 90.43% is a historical selection score.
S002 remains unchanged. Prepare a candidate CSV; Kaggle upload stays with the team.


## D-E023 / D-E024 — nonlinear and fused feature classification

 the current linear head limits use of ImageNet representations.
Test exactly four RBF SVMs: V2 alone and equal V2+original-ConvNeXt feature fusion,
each C=10 and C=100. Gamma fixed 1.0. L2-normalize each image's encoder vector,
concatenate and divide by sqrt(number of encoders). This uses no estimated
validation/test statistics. No gamma grid, new encoders, calibration or external data.
SVC probability=False, break_ties=True, tol=.001, max_iter=-1, cache1024MB, seed42.
Retain all negative outcomes and convergence status. Classification labels only;
SVM margins are not calibrated probabilities, so no invented log-loss/confidence.

Original 4261/1066 fitting/validation IDs and classes.csv order. Validate source
feature IDs/labels/split and frozen source checkpoint hashes. No test data used.
Compare to E021: 964/1066. Choose highest original correct count; ties fewer
encoders then lower C. Eligibility for confirmation: at least969 (+5 correct).
Conditional E024: fit winning settings afresh on existing seed1337 assignment,
compare directly with its fresh V2 reference944/1066. No parameter search or new
split. Confirmation reuse and repeated model selection remain limitations.
Only treat it as a new candidate if it beats944; no promise of statistical or
independent-test improvement. No automatic test inference/upload in this suite.


See E023 note for exact finite search, provenance and limitations. No scores yet.


## D-E025 — full ConvNeXt V2 encoder adaptation

 fitting the actual image representation can outperform frozen heads.
Start from E021 original-fold checkpoint, never S003 (which saw all labels).
Source SHA256 b0884764da64382568404e178c1118c9f0d5c8e8c5e4e03b8da886bad2e7204a.
Keep shared 4261/1066 split/class order and pinned ImageNet-only source.

Matched two conditions, both reset to exact E021 parent: augmented head-control
and full encoder adaptation. Three fixed epochs, seed42, AdamW head1e-4,
backbone1e-5, weight_decay.01 (no decay norm/bias), smoothing.1, gradient clip1,
cosine multiplier1 to.1. Microbatch4, accumulate8 (effective32, final tail
normalized by actual size). Encoder eval mode suppresses stochastic layers;
gradients update full parameters only in treatment. No new grid or epoch extension.

Train RRC224 (scale.7–1, ratio.8–1.25), flip.5, mild same E016 jitter.
Validation retains the published full-image 384 squash transform. The lower
training resolution reduces Mac backward cost; both conditions have it, so
the adaptation comparison controls for it. Same actual per-ID/epoch augmentation
hashes and shuffled order required in both arms. Full-source checkpoint/policy
unchanged for validation. Initial full validation must reproduce E021964 correct.

Diagnostic first: 16+16 real-image one-epoch smoke, not an accuracy experiment.
If full-backprop diagnostics fail memory, record failure and reserve a new
last-stage run/config rather than silently relabeling the method. Report timing;
no inference about full-epoch accuracy from diagnostic rows. Mac must stay awake.

Select earliest maximum validation accuracy among only three declared epochs.
Require all frozen head-control tensors unchanged, treatment encoder changed,
finite loss, expected optimizer steps, matching inputs, independent full-image
reload for both saved heads. Report parent/control/treatment paired outcomes and
all epochs including negative results. Confirmation, all-data refit and test
predictions require separate recorded decisions; do not promote automatically
from a small original-fold gain. CUDA/AMP remain unverified until actually run.


### D-E023 outcome

All RBF variants regressed:958,956,955,955 correct versus linear V2 964.
Saved-estimator parity and convergence passed. E024 skipped as predeclared.
Do not adopt or expand the grid. E025 separately tests full encoder adaptation.


### D-E025 interruption

User stopped for battery after first head-control validation. Preserve the
incomplete run and saved checkpoint; register user-interrupted status as failed
with no final score. Partial950/1066 regresses versus964; full treatment unrun.
Diagnostic backpropagation/reload and31 tests pass. No new accuracy claim.
Restart both conditions with new IDs from E021 when charged; optimizer state
was not saved. S003 remains current. See run note/compact interruption evidence.


## D-E099-JZ / D-E100-JZ — final independent V2 and S010 checks

Jason authorized last pushes. E099 selects exactly three linear SVM penalties
using fitting-only CV on already verified V2 features. E100 tests only20% and50%
V2 probability blends against S010 development982 correct, require +3, tie lower
V2 weight. No label-only blending, broad grid or new encoder. S010 arrays are
not locally available: prepare a private export and wait for actual files.
Never claim unexecuted blend results. Preserve all prior CSVs. See run notes
for checks, source roles, actual execution and limitations.


### D-E099-JZ outcome

Three fitting-only CV penalties selected C1. Calibrated linear SVM regressed
by7 validation images (957 versus964); preserve negative result and existing
V2 head. Saved-bundle exact prediction parity passed. E100 remains separate.


### D-E100-JZ outcome — retain S010

Actual supplied S010 scores pass source checksum/order checks.20%/50% V2 blends
regress by8/13 correct (974/969 versus982). Both fail gate; no new submission.
S010 independently reconstructed all1340 test labels from pinned cached members,
including exact original Windows CSV bytes. Git LF checksum differs only by
line endings. Source scores remain private/ignored. No official test-score or
fresh-image inference claim. See run note for scoped/full-suite check outcomes.


## D-S010-FREEZE — final reproducibility cleanup

2026-12-05. Jason requested the most effective final push. Retain S010; both
predeclared V2 blends and the calibrated V2 SVM regressed. No new model sweep.
Fix the miniature test model to implement the existing pretrained_backbone API;
keep production preprocessing unchanged. Actual-image float32 batch-size checks
retain exact labels and use1e-7 probability tolerance, rather than invalid1e-12
precision. Saved-classifier roundtrips remain strict. Clear generated notebook
outputs under AGENTS policy and verify all source cells unchanged and parseable.
All92 tests pass after cleanup. No weights, training configuration or selected
CSV bytes changed. Add FINAL_S010_HANDOFF with actual scores, both line-ending
hashes, reproducible cached-score command and missing private Gradescope assets.
Codex implemented/checked under Jason direction. No Kaggle or Gradescope upload.


## D-E101-JZ / D-E102-JZ — last calibration and bounded adaptation

Jason requested calibration followed by fine-tuning directly on main. E101 uses
three fitting-only frozen V2 OOF heads and one bounded temperature, fixed20%
blend, +3-image gate. E102 uses one complete full V2 epoch against the preserved
matching control's first epoch to fit the remaining deadline window. It is a
new shorter experiment, not completion of the original3-epoch plan. Confirm
actual input/order hashes and optimizer steps, preserve old checkpoints, run
independent image reload before use. See notes for exact settings/conditions.
No late/automatic upload or unmeasured gain.


### D-E101-JZ outcome

Fitting-only OOF temperature1.1593 improves NLL but fixed blend remains974/1066
versus S010982. Reject candidate, keep S010. Partition/coverage and all-label
replay passed. E102 one-epoch adaptation is a separate declared experiment.


### D-E102-JZ outcome — reject the shortened adaptation recipe

One full V2 epoch940/1066 versus frozen parent964 and matched control950.
Actual augmentation/order hashes and134 optimizer steps match. Saved model
independently reproduces every validation label; encoder/head updated. Do not
promote, extend epochs, blend or export. The original3-epoch plan is not claimed
complete. Calibration also failed to improve S010, which remains selected.
Thread-limit application for future wrapper runs is fixed; the actual source
and execution caveat are preserved. Spencer handles Gradescope, per Jason.
