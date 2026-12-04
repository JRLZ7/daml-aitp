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
