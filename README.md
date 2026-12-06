# MIT Indoor67 Scene Classification

Duke Applied Machine Learning AI Training Program — Fall 2026.
Predict one of 67 indoor scene categories for each competition test image.

**Deadline:** December 5, 2026, at 11:59 p.m. Eastern, for both Kaggle and Gradescope.

## 1. Open the repository

Clone this repository using its GitHub **Code** button if you do not already have
it. Open a terminal in the cloned `daml-aitp` folder. Run all commands below there.

Check your current branch and local changes:

```bash
git status
git branch --show-current
```

`main` is the shared reviewed version. Start new tasks on separate branches
from updated main; the historical `jason-zhou` and `skolodny/initialTesting`
branches are preserved as sources of this integration. Save your own work before
switching branches and do not switch a checkout another agent is actively using.

**For teammates and Codex:** read [AGENTS.md](AGENTS.md), the
[shared workflow](docs/TEAM_WORKFLOW.md), [decision log](docs/DECISIONS.md), and
[experiment recording guide](experiments/README.md) before editing. The shared
workflow includes a ready-to-copy Codex handoff prompt. The
[integration review](docs/INTEGRATION.md) explains what was kept from each branch.

## 2. Set up Python once

Use **Python 3.11** for the shared project environment. The initial local setup
was verified with Python 3.11.9. You can keep other Python versions installed;
create this project's environment using 3.11 explicitly.

On macOS or Linux, after installing Python 3.11:

```bash
python3.11 --version
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, with Python 3.11 and the Python launcher installed:

```powershell
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of
`python` for subsequent commands; activation is optional.

Check the installation:

```bash
python --version
python -m pip check
python -c "import torch, torchvision, pandas, sklearn, kagglehub; print('Imports OK'); print('PyTorch:', torch.__version__)"
```

`requirements.txt` lists the project dependencies. To reproduce the initial
macOS/Python 3.11 dependency versions, use the following instead of the regular
requirements install:

```bash
python -m pip install -r requirements-macos-py311.lock.txt
```

The lock file records the original baseline Mac environment, including notebook
tools removed from the current minimal requirements. It is retained for provenance. Other operating systems and
GPU setups may need compatible PyTorch packages and their own version records.

## 3. Download the Kaggle competition data

1. Sign in to the [course competition](https://www.kaggle.com/competitions/daml-aitp-fall-26-challenge).
2. Join your assigned team's Kaggle team and accept the competition rules.
3. Generate an API token in [Kaggle settings](https://www.kaggle.com/settings/api).
4. With the project environment active, run:

```bash
python scripts/download_data.py daml-aitp-fall-26-challenge --login
```

Enter your token at the private prompt. Keep it out of source code, notebooks,
Git commits, and chat. Each teammate downloads their own data copy.

The script downloads files into `data/raw/`. Inspect the result and extract any
remaining image archive so the folder structure is:

```text
data/raw/
  train.csv
  test.csv
  classes.csv
  sample_submission.csv
  images/
    train/
    test/
```

Use the competition files, rather than the public Indoor67 mirror. The course
files contain the exact split and identifiers required for this challenge.

If credentials are already configured, omit `--login`. For more details and
custom download locations, see [data/README.md](data/README.md).

## 4. Check the downloaded data

Run this after arranging the files above:

```bash
python scripts/prepare_data.py
```

This checks the CSV schemas, IDs, class labels, image paths, and whether every
image decodes. It then saves a stratified 80/20 split of the labeled training
records using seed 42 from `config.yaml`.

The expected data counts are **5,327 training images, 1,340 test images, and 67
classes**. The split contains **4,261 fitting images and 1,066 validation images**.
Use the committed assignments in [splits/README.md](splits/README.md) for all
baseline comparisons; do not regenerate a different split for each experiment.

An image's path is `data/raw/images/` plus its CSV `file_path` value.

## 5. Work on the project

In each new terminal session, open the repository and activate the environment:

```bash
source .venv/bin/activate
```

Windows PowerShell: `.\.venv\Scripts\Activate.ps1`.

Reusable training, features, and inference use `.py` modules. Populated notebooks
are retained for exploration and explaining results; they call the same shared
code. In VS Code, select the interpreter inside `.venv`. Run `deactivate` when
you are finished in a terminal.

For optional notebooks, install and launch:

```bash
python -m pip install -r requirements-notebooks.txt
python -m jupyterlab
```

Open `notebooks/01_data_exploration.ipynb` for data inspection or
`notebooks/02_baseline.ipynb` for Spencer's classical baseline and error analysis.
Both use `data/raw/`, `classes.csv`, and the committed shared split. Notebook 02
loads recorded results by default; it does not silently retrain or overwrite runs.
Run all cells on your local course data, then clear outputs before committing:

```bash
python scripts/clear_notebook_outputs.py notebooks/01_data_exploration.ipynb notebooks/02_baseline.ipynb
```

## Run the classical baseline

Spencer's RGB-thumbnail/histogram + SVM method is shared by the CLI and notebook:

```bash
python -m src.classical --config configs/classical.yaml --run-id E010-classical-integration-v1 --owner "YOUR NAME"
```

The documented integration run ID may already be recorded. For a new rerun, first
choose a fresh ID, copy the pre-run note to `experiments/notes/YOUR_RUN_ID.md`,
update its hypothesis/ownership, and replace the command's run ID. Existing IDs
and output directories are never reused. Original Spencer metrics remain under
`experiments/metrics/spencer-original/`; reruns have independent provenance.

The fixed recipe uses an 816-dimensional RGB-thumbnail/histogram representation,
training-only StandardScaler, and LinearSVC(C=0.01). It also runs a most-frequent
reference. No ImageNet or external scene data is used for these classical fits.
**Verified integration rerun:** 1.50% most-frequent and 8.35% SVM accuracy;
all 1,066 SVM predictions match Spencer's original records.
See [the integration run note](experiments/notes/E010-classical-integration-v1.md).
Notebook 02 can display tracked compact results even without local checkpoints.
To explicitly train from the notebook, follow its fresh-ID/environment instructions;
normal notebook execution only reads the recorded run.

## Train the frozen ResNet-50 baseline

Use the committed shared split. From the repository root:

```bash
python -m unittest discover -s tests -v
python -m src.train --config configs/baseline.yaml --run-id E001-seed42-v1
```

**Measured E001 baseline:** 77.77% local validation accuracy (829/1,066),
selected at epoch 30. All validation predictions reproduced after checkpoint reload.
See [the completed run note](experiments/notes/E001-seed42-v1.md) for details.

The first run downloads the official ImageNet-1K ResNet-50 V2 weights. It extracts
fixed features once, then trains a linear classifier for 30 epochs. The encoder
stays frozen. See the [recipe decision](docs/DECISIONS.md#d009--e001-frozen-feature-training-recipe)
and [run note](experiments/notes/E001-seed42-v1.md) for rationale and limitations.

`configs/baseline.yaml` controls model training. Root `config.yaml` is used for
split preparation only.
The trainer records the resolved config, code commit, environment, checkpoint
source/checksums, learning curves, validation predictions, and per-class results
in ignored `outputs/E001-seed42-v1/`, and appends a row to `experiments/results.csv`.
The full model is saved as `outputs/E001-seed42-v1/best.pt`; no external pretrained
weights download is needed when reloading it for inference.

Run IDs and output directories cannot be reused. For a new experiment, prepare
`experiments/notes/YOUR_RUN_ID.md`, choose a new run ID, and record what changed.
For new runs, add `--owner "YOUR NAME"` to record who executed the run; this
is separate from contribution credit in run notes. Use `--device cpu`, `--device mps`, or `--device cuda` to override automatic device
selection. Changing hardware may cause numerical differences.

To re-evaluate the saved baseline on its recorded validation set:

```bash
python -m src.evaluate --checkpoint outputs/E001-seed42-v1/best.pt --output-dir outputs/E001-seed42-v1-recheck
```

The example run and recheck already exist on Jason's machine. Use a new run ID
and matching pre-run note to train another model, or a new output directory to
re-evaluate. The recheck directory must not already exist. Compare its `val_predictions.csv`
with the original run's predictions. To verify labels, probabilities, hashes,
and unchanged encoder tensors automatically (requires the original downloaded
ImageNet checkpoint in the local torch cache):

```bash
python scripts/verify_baseline.py --run-dir outputs/E001-seed42-v1 --recheck-dir outputs/E001-seed42-v1-recheck
```

Do not modify run artifacts to make a verification pass. Do not treat re-evaluating the same checkpoint
on the same split as a new model-selection experiment.

When ready to generate a competition CSV (this command does not upload it):

```bash
python -m src.predict --checkpoint outputs/E001-seed42-v1/best.pt --output submissions/E001-seed42-v1.csv
```

The predictor preserves sample-submission ID order and uses the class order saved
with the checkpoint. Test prediction code is available; real test inference is
separate from the first baseline training/validation run.

Next: inspect validation errors, compare fine-tuning and context/resolution
changes, and confirm finalists. Fine-tuning is not implemented in this trainer.

## Screen stronger frozen ImageNet backbones

Install the updated requirements (includes pinned `timm==1.0.22`), then run:

```bash
python -m pip install -r requirements.txt
python -m src.train --config configs/convnext_frozen.yaml --run-id E013-convnext-frozen-v1 --owner "YOUR NAME"
python -m src.train --config configs/deit3_frozen.yaml --run-id E013-deit3-frozen-v1 --owner "YOUR NAME"
```

These reserved IDs require their committed pre-run notes and cannot be reused.
For another execution, create a fresh note and ID. Each command downloads an
immutable ImageNet-22k -> ImageNet-1k checkpoint, extracts frozen features using
its published test transforms, and trains the same 30-epoch linear-head recipe.
This compares full pretrained setups, including their different preprocessing.
Weights/caches remain ignored under `outputs/RUN_ID/`; summaries and source hashes
are saved there. No test predictions or Kaggle uploads occur during training.
The baseline Mac lock file predates timm; use each run's environment.txt for exact
backbone-screen dependency versions.

Re-evaluate a saved model without downloading pretrained weights:

```bash
python -m src.evaluate --checkpoint outputs/E013-convnext-frozen-v1/best.pt --output-dir outputs/E013-convnext-frozen-v1-recheck
```

Use a fresh recheck output directory. For larger backbones, `src.evaluate` and
`src.predict` accept `--batch-size 8` (default 32). Verify a completed run with:

```bash
python scripts/verify_backbone.py --run-dir outputs/E013-convnext-frozen-v1 --recheck-dir outputs/E013-convnext-frozen-v1-recheck
```

**Measured E013 results on the same 1,066 validation images:**

| Frozen encoder | Correct | Accuracy | Selected epoch |
| --- | ---: | ---: | ---: |
| ResNet50 E001 reference | 829 | 77.77% | 30 |
| ConvNeXt-Base | 947 | **88.84%** | 9 |
| DeiT-III Base | 924 | 86.68% | 18 |

Both new checkpoints pass frozen-encoder and full-image reload verification.
Keep ConvNeXt as the strongest measured single model. These are local validation
scores, not Kaggle scores. Architecture, pretraining and preprocessing differ.
See [the comparison](experiments/metrics/E013-backbones-v1/comparison.csv) and
[paired results](experiments/metrics/E013-backbones-v1/summary.json).
An ensemble and confirmation split are future experiments, not measured gains.
Both backbones use the existing `src.predict`
interface when final inference is separately requested. Run notes under
`experiments/notes/E013-*-frozen-v1.md` document settings and measured outcomes.

### ConvNeXt submission candidate

The exact generated CSV is archived at
[`submissions/final/convnext_E013_S002.csv`](submissions/final/convnext_E013_S002.csv).
It contains 1,340 validated predictions from the E013 ConvNeXt checkpoint.
See [the S002 record](experiments/notes/S002-convnext-submission-v1.md) for the
inference command, checksums, and local weight path. Upload this CSV to Kaggle,
then retain the actual submission ID/timestamp and score. Upload and final
submission selection have not been verified. Trained weights remain local.

The separately requested fine-tuned candidate is archived at
[`submissions/final/convnext_finetuned_E015_epoch3_S003.csv`](submissions/final/convnext_finetuned_E015_epoch3_S003.csv).
It uses a fixed independent ConvNeXt fine-tuning epoch-3 snapshot with **89.12%
local validation** (950/1,066), verified full-image reload, and 1,340 test
predictions in sample order. See [S003 provenance](experiments/notes/S003-convnext-finetuned-submission-v1.md).
Later E015 training results do not change this CSV. Its Kaggle score is unknown.

## Requested architecture screen

The requested architecture screen uses the reviewed, pinned checkpoint catalog
in `configs/backbone_sources.json`. E022 completed its bounded run; E023 is the
separately authorized unlimited continuation. Preserve both suites' status files.
For a new unlimited continuation (reserve a unique suite ID and pre-run note):

```powershell
.\.venv\Scripts\python.exe -u -m src.backbone_screen --suite-id YOUR_NEW_SUITE_ID --owner "YOUR NAME" --no-deadline --reuse-suite outputs/E022-architecture-screen-v1/status.json --cpu-threads 4 --batch-size 8
```

Use `--deadline 2026-12-03T20:00:00-05:00` instead of `--no-deadline` for an
explicit bounded run. The scheduler reuses exact verified completed checkpoints,
profiles remaining permitted identities, trains fixed frozen heads sequentially,
and verifies each saved checkpoint on full validation images. Read `status.json`
and `comparison.csv` in the suite output for actual outcomes; pending, failed,
and provenance-deferred entries have no accuracy claim. BEiT remains deferred
pending permission for its tokenizer provenance. A suite cannot overwrite itself.

## Independent ConvNeXt fine-tuning and validation ensembles

The new final-stage trainer starts from the pinned ImageNet source and does not
need another teammate's scene checkpoint. It first trains an independent frozen
head control, then fine-tunes only the final encoder stage and scene head:

```powershell
.\.venv\Scripts\python.exe -m src.finetune --config configs/convnext_finetune.yaml --run-id YOUR_RUN_ID --owner "YOUR NAME"
```

Prepare notes for both `YOUR_RUN_ID` and `YOUR_RUN_ID-control` before executing.
Use unique IDs; E015-convnext-independent-v1 is reserved. The committed config
uses this Windows checkout's `data/` layout; set `data.directory` to `data/raw`
on a machine with the canonical layout. The committed split and hashes still
apply. Install requirements first. CPU execution caches roughly 3.5GB of float32
frozen-stage activations under ignored outputs; this uses fixed deterministic
288px views and does not implement random augmentation. The first invocation
downloads the pinned ImageNet weights. Training runs 30 head epochs and 10
final-stage epochs, records failures/results, and verifies full-image reload.
The parent output holds the fine-tuned `best.pt`; the `-control` output retains
the independent frozen model even if fine-tuning regresses. Both use the existing
`src.evaluate` and `src.predict` interfaces. Compare their actual metrics before
selecting either. A CPU run may take substantially longer than the earlier MPS runs.

Verify that every tensor outside the final encoder stage and scene head stayed
unchanged, and that the saved control head reproduces its cached probabilities:

```powershell
.\.venv\Scripts\python.exe -m src.verify_finetune --control-dir outputs/YOUR_RUN_ID-control --run-dir outputs/YOUR_RUN_ID
```

This supplements the trainer's full-image fine-tuned checkpoint reload check.

To evaluate a fixed equal-weight ensemble from **full** validation probabilities:

```powershell
.\.venv\Scripts\python.exe -m src.ensemble --predictions outputs/MODEL_A/val_predictions.csv outputs/MODEL_B/val_predictions.csv --data-dir data --run-id YOUR_ENSEMBLE_ID --owner "YOUR NAME"
```

Create its pre-run note first. The first CSV is the paired-comparison reference.
The command aligns IDs and class probability columns against the shared loader,
validates labels and distributions, and writes the averaged probabilities,
accuracy, log loss, and corrections/regressions. Compact archived CSVs containing
only predicted labels and confidence are insufficient and are rejected. This
is a validation-analysis command; it does not create a standalone ensemble model
or a test submission. No new score is implied by implementing these paths.

## SVM searches, category voting and discriminant stacking

These commands use locally generated checkpoints/features, which are not in Git.
Reserve new run IDs and notes before running. The committed configs reference the
actual independent E015/E017/E020/E022 artifacts; edit copies for other inputs.
Do not rerun an existing ID or replace another run's outputs.

Search linear-SVM regularization, scaling and class weighting using fitting-only
three-fold CV, then sigmoid-calibrate the selected pipeline and evaluate the main
validation once:

```powershell
.\.venv\Scripts\python.exe -m src.svm_search --config configs/linear_svm_search.yaml --run-id NEW_SVM_ID --owner "YOUR NAME"
```

For fine-tuned features, first extract a new cache from the exact saved E015
checkpoint and verified unchanged-prefix activations:

```powershell
.\.venv\Scripts\python.exe -m src.tuned_features --checkpoint outputs/E015-convnext-independent-v1/best.pt --activation-directory outputs/E015-convnext-independent-v1 --data-dir data --run-id NEW_CACHE_ID --owner "YOUR NAME"
```

Copy `configs/finetuned_linear_svm_search.yaml`, point its `cache_directory` at
`outputs/NEW_CACHE_ID`, then use that config with `src.svm_search`. The cache must
match the exact encoder checkpoint hash. A fine-tuned encoder has seen all fitting
labels: its head-only CV scores are conditional diagnostics, not an unbiased
end-to-end performance estimate. Saved SVM bundles use `src.classifier_screen
evaluate` / `predict` (see `--help`); no new test inference is part of these searches.

Compare fixed majority voting and equal-probability averaging:

```powershell
.\.venv\Scripts\python.exe -m src.voting combine --config configs/three_model_voting.yaml --run-id NEW_VOTING_ID --owner "YOUR NAME"
.\.venv\Scripts\python.exe -m src.voting verify-images --manifest outputs/NEW_VOTING_ID/manifest.json --output-dir outputs/NEW_VOTING_ID/full-image-recheck --batch-size 8
```

The manifest pins checkpoint and prediction hashes. Hard ties use mean probability
among tied classes, then class order. Hard vote fractions are not calibrated
probabilities. These commands evaluate validation images; they do not submit to Kaggle.

Learn category weights from fitting-only OOF predictions of the three frozen
backbones and compare against the exact same members with equal weights:

```powershell
.\.venv\Scripts\python.exe -m src.category_voting train --config configs/category_voting.yaml --run-id NEW_CATEGORY_ID --owner "YOUR NAME"
.\.venv\Scripts\python.exe -m src.category_voting verify-images --manifest outputs/NEW_CATEGORY_ID/manifest.json --output-dir outputs/NEW_CATEGORY_ID/full-image-recheck --batch-size 8
```

Outputs include `weights.csv`, fitting-fold IDs/OOF predictions, per-category
validation precision/recall/F1, confusion pairs and model strengths/weaknesses.
Validation category reports are descriptive; they do not fit the weights. The
verification writes hashed fresh full-image member probabilities for stacking.

Train both fixed discriminant stackers (shrinkage LDA and PCA20/regularized QDA)
on the OOF model probabilities, with scalers/PCA fitted only on fitting data:

```powershell
.\.venv\Scripts\python.exe -m src.discriminant_stack train --oof-directory outputs/NEW_CATEGORY_ID --run-id NEW_STACK_ID --owner "YOUR NAME"
.\.venv\Scripts\python.exe -m src.discriminant_stack verify --checkpoint outputs/NEW_STACK_ID/lda/bundle.joblib --member-probabilities outputs/NEW_CATEGORY_ID/full-image-recheck/member_probabilities.npz --output-dir outputs/NEW_STACK_ID/lda/full-image-recheck
```

Repeat verification with `qda` in both paths. It runs the reloaded meta-model on
verified fresh image outputs without repeating unchanged encoders. No method here
fits on test images or labels. This shared validation has guided many experiments;
its scores are not independent test confirmation. See D-E024 through D-E029 and
their per-run notes for actual outcomes, failures and limitations.

## Upstream ConvNeXt handoff and S002

## Get the same ConvNeXt model as Jason

Download **convnext_S002.zip** from Jason's private team share into Downloads.
From the project folder, run:

```bash
python scripts/convnext_model.py install
```

This installs the exact trained S002 model at the expected path, with automatic
checksum verification. No retraining or manual model setup is needed.
[Two-step teammate instructions](docs/GET_CONVNEXT.md) include alternate download
paths and the file Jason needs to share. The trained model is not stored in Git.

## Local augmented-feature and view experiments

With the pinned E013 checkpoint and feature cache available locally:

```bash
python -m src.view_experiments --config configs/view_experiments.yaml --owner "YOUR NAME" --device mps
```

Reserved run IDs/output directories cannot be reused; copy the YAML and matching
pre-run notes with fresh names for a new run. The fixed suite reproduces the
original head, compares training with cached augmented fitting views, and tests
a fixed ten-view inference policy on both heads. Encoder weights stay frozen.
No competition-test predictions are generated by this experiment command.

Each multiview condition writes a recipe. When separately requested, automated
submission inference is available through:

```bash
python -m src.views --recipe outputs/E017-E019-views-v1/E018-original-tenview-v1/recipe.json --output submissions/views_E018.csv --device mps
```

**Measured local validation:** original control 88.84%, augmented head 88.56%,
original-head ten-view 88.93%, augmented-head ten-view **89.77%** (957/1066).
The combined recipe is provisional pending predeclared fresh-head confirmation;
no updated Kaggle score is known. See
[the comparison](experiments/metrics/E017-E019-views-v1/comparison.csv).

The recipe pins trained weights and image policy. This generates a CSV, not a
Kaggle upload. Ten-view inference needs ten encoder passes per image. See the
E017–E019 run notes and decisions for controls, settings and actual outcomes.

## GPU teammate: augmented ConvNeXt fine-tuning

Follow [the GPU handoff](docs/GPU_HANDOFF.md) for Python/CUDA setup, private parent
weight transfer or a recorded rebuild, Windows/Linux commands, smoke testing,
full training and independent checkpoint verification. The default experiment
compares head-only adaptation with full-network adaptation for five epochs.

Start with a short diagnostic on your NVIDIA machine:

```bash
python -m src.adapt --config configs/convnext_augmented_finetune.yaml --suite-id E016-YOURNAME-smoke-v1 --owner "YOUR NAME" --device cuda --smoke
```

For the full run, first copy the E016 pre-run note to match your new suite ID,
record owner/settings and commit it. Then:

```bash
python -m src.adapt --config configs/convnext_augmented_finetune.yaml --suite-id E016-YOURNAME-cuda-v1 --owner "YOUR NAME" --device cuda
python scripts/verify_adaptation.py --suite-dir outputs/E016-YOURNAME-cuda-v1 --device cuda
```

Get the trained parent weights before either command; they are not in GitHub.
Default microbatch 8 and accumulation 4 produce effective batch 32. The handoff
explains memory overrides and a lighter `--scope last-stage` option. `--device
mps`/`cpu` run without CUDA AMP. Smoke results are diagnostic only, not validation
performance; full CUDA training remains unmeasured until a teammate runs it.
Local full-network/head-only MPS diagnostics and independent checkpoint reload
checks passed, along with 24 unit tests; see the handoff for exact evidence.

**Reported Kaggle public score for S002:** 0.88805 (88.805%), reported by Jason
on December 2; local validation remains 88.84%. These are separate evaluations.
The Kaggle submission ID/timestamp has not yet been recorded.

## Compare center cropping with whole-image padding

E011 keeps ResNet-50 frozen and repeats the E001 head recipe. It compares the
original center crop with aspect-ratio-preserving resize and mean-color padding.
These are preprocessing experiments; new ResNet-50 fine-tuning is deferred.

```bash
python -m src.train --config configs/center-control.yaml --run-id E011-center-control-v1 --owner "YOUR NAME"
python -m src.train --config configs/letterbox.yaml --run-id E011-letterbox-v1 --owner "YOUR NAME"
```

Run IDs are reserved/immutable; create a fresh note and ID for another rerun.
See [the control note](experiments/notes/E011-center-control-v1.md) and
[the whole-image note](experiments/notes/E011-letterbox-v1.md) for exact settings.
**Measured:** the center control reproduced 77.77% (829/1,066); padding reached
77.20% (823/1,066). Keep center cropping as the reference. See
[the comparison](experiments/metrics/E011-preprocessing/comparison.csv).

New checkpoints store preprocessing explicitly; existing checkpoints retain
ImageNet V2 center cropping. The same evaluate/predict commands load either policy.

## Run the regularization experiment

After the E001 feature cache and checkpoint exist locally:

```bash
python -m src.regularization --config configs/regularization.yaml --owner "YOUR NAME"
```

This fits four L2 linear classifiers on the same frozen features and saves each
as a full scene checkpoint under `outputs/E009-regularization-v1/`. It compares
validation accuracy, log loss, and corrected/regressed examples with E001.
The test set is not used. The [suite note](experiments/notes/E009-regularization-v1.md)
records the hypothesis, settings, and limitations.

**Measured E009 result:** all four fits converged; none exceeded E001. Best
within the suite was C=0.1 at 77.58%, so the 77.77% baseline remains our reference.
See [the comparison](experiments/metrics/E009-regularization-v1/comparison.csv).

Suite IDs cannot be reused;
copy the config and prepare a new note/ID for an intentional repeat.

## 6. Save and share work with Git

Use a fresh task branch from updated main for new work:

```bash
git fetch origin
git switch main
git pull --ff-only
git switch -c codex/YOUR-NAME-TASK
```

Check that your working tree is clean before switching. Do not work concurrently
on the same task branch or checkout. Keep source history intact; use reviewed
pull requests into main rather than directly replacing files from another branch.
See [the full team workflow](docs/TEAM_WORKFLOW.md).

While working, fetch updates and inspect your branch:

```bash
git fetch origin
git status
```

If your branch tracks its remote branch and your working tree is clean, use
`git pull --ff-only` to receive updates on that branch. Bring changes from other
branches into yours through your team's agreed pull-request or merge workflow.

After making changes:

```bash
git diff
git status --short
git add path/to/changed-file
git diff --cached
git commit -m "Describe your change"
git push -u origin HEAD
```

Replace `path/to/changed-file` with the actual file; repeat for additional files.
Review staged changes before committing. Pushing shares your current branch;
use a pull request to propose merging it into the team's main branch.

Track code, dependency versions, configs, split IDs, concise experiment results,
and selected final CSVs under `submissions/final/`. `.gitignore` excludes local
data, credentials, environments, weights, and temporary outputs. Ignore rules
do not remove files that are already tracked.

## Decisions and experiment records

Read the [decision log](docs/DECISIONS.md) for what we chose, why, alternatives,
tradeoffs, and evidence. Important decisions must be documented as work proceeds.
Mark ideas as hypotheses until experiments support them.

The [experiment plan](experiments/PLAN.md) describes our questions and priorities.
Follow [the experiment recording guide](experiments/README.md) before running
models; save configs, individual validation predictions, timing, and outcomes.
`experiments/results.csv` is the index of measured runs, including failed runs.
See `experiments/results.csv` and run notes for measured results; planned runs
have no score until execution completes.

## Completed-model diversity and joint-feature SVM

The four-member category recipe adds the already completed ViT AugReg to the
E028 members. Its verified validation is966/1066 (90.62%); all four fresh-image
members and both ensemble outputs match. Fit weights on fitting-only OOF
predictions and verify image inference:

```powershell
.\.venv\Scripts\python.exe -m src.category_voting train --config configs/four_model_category.yaml --run-id NEW_FOUR_MODEL_ID --owner "YOUR NAME"
.\.venv\Scripts\python.exe -m src.category_voting verify-images --manifest outputs/NEW_FOUR_MODEL_ID/manifest.json --output-dir outputs/NEW_FOUR_MODEL_ID/full-image-recheck --batch-size 4 --cpu-threads 2
```

The joint-feature SVM (E038, verified961/1066)
normalizes each encoder's embedding per image, concatenates in config order,
selects C/scaling using fitting-only CV, and exports all encoders with the head.
Existing single-encoder bundles remain compatible. Synthetic fitting/export/image
reload checks pass, including component order/dimension checks.

```powershell
.\.venv\Scripts\python.exe -m src.svm_search --config configs/multifeature_svm.yaml --run-id NEW_MULTI_SVM_ID --owner "YOUR NAME"
.\.venv\Scripts\python.exe -m src.classifier_screen evaluate --checkpoint outputs/NEW_MULTI_SVM_ID/best_bundle.joblib --data-dir data --split-dir splits --output-dir outputs/NEW_MULTI_SVM_ID/full-image-recheck --batch-size 4 --cpu-threads 2 --device cpu --reference-predictions outputs/NEW_MULTI_SVM_ID/val_predictions.csv
```

The optional reference argument requires matching IDs/classes/targets, all
prediction labels and probabilities within1e-5, and saves hashed verification.
Multi-encoder evaluation also preserves source-bound fresh pooled features for
later declared comparisons without repeating unchanged image encoders.

E038 selected C1/no scaling with fitting-only CV and verified961/1066. The fixed
E039 comparison applied shrinkage LDA to all four full embeddings, scoring943/1066
with all fresh-output checks passing. Neither improves E037966. This differs
from E029's LDA on class probabilities. Reproduction requires
E038's successfully verified fresh-feature cache and checks all source hashes,
IDs/classes/split and ordered dimensions before evaluating the reloaded head:

```powershell
.\.venv\Scripts\python.exe -m src.embedding_lda --config configs/embedding_lda.yaml --run-id NEW_EMBEDDING_LDA_ID --owner "YOUR NAME"
```

The next inference test, E040 (unmeasured), uses fixed low/center/high crop
positions along each resized image's long axis, preserving each published input
size/resize/normalization and E037 weights. Average complete per-view ensembles
equally; no view or weight search. It reuses hash-verified center outputs and
computes the extra views from actual images, reusing identical square views only
where the deployed crop_pct1 policy proves equivalence. Synthetic image
evaluation/prediction and63 project checks pass; actual four-policy crop shapes
were preflighted. This needs the E037 artifacts and archived fitting-context audit.

```powershell
.\.venv\Scripts\python.exe -m src.context_voting evaluate --config configs/context_voting.yaml --run-id NEW_CONTEXT_ID --owner "YOUR NAME"
# Implemented and tested on synthetic images; no new course test submission yet.
.\.venv\Scripts\python.exe -m src.context_voting predict --manifest outputs/NEW_CONTEXT_ID/manifest.json --data-dir data --mode weighted --batch-size 4 --cpu-threads 2 --output submissions/context_candidate.csv
```

The lightweight E041 calibration test fits four temperatures on
E037's fitting-only OOF predictions, then optionally learns four regularized
global model factors. It saves parameters before validation reads and verifies
both policies on hashed fresh-image outputs. E042 predeclares applying those
same policies to E040's three views without refitting. Synthetic fitting,
manifest reload, actual image prediction and66 project checks pass. E041 verified
962temperature-only/965temperature+global, below E037966; E042 remains queued
with exactly those fitted parameters and no refitting.

```powershell
.\.venv\Scripts\python.exe -m src.temperature_voting train --config configs/temperature_voting.yaml --run-id NEW_TEMPERATURE_ID --owner "YOUR NAME"
# Copy/update calibration_directory/context_directory paths for fresh run IDs.
.\.venv\Scripts\python.exe -m src.temperature_voting combine-context --config configs/calibrated_context.yaml --run-id NEW_CALIBRATED_CONTEXT_ID --owner "YOUR NAME"
.\.venv\Scripts\python.exe -m src.context_voting predict --manifest outputs/NEW_TEMPERATURE_ID/temperature_global/manifest.json --data-dir data --mode weighted --output submissions/calibrated_candidate.csv
```

Fitting meta-NLL is not independent CV performance. No validation labels enter
calibration, and no new course test CSV has been generated by these new paths.

## Augmented training of the current ConvNeXt

The outstanding E023 backbone screen is paused by Spencer's instruction. Current
best verified validation is E037 category voting,966/1066 (90.62%);92% requires
981/1066. The main validation has been used repeatedly for model selection.

E031 completed five fitting activation views (center plus four deterministic
augmentations), with all provenance/ID/hash checks. E032 finished20epochs of
final-stage/head label smoothing and EMA, retaining epoch0:951center/950TTA/
959fixedblend, all image checks pass. It did not improve center validation.
E034 is now running manifold mixup from the independent frozen control; the deeper
fallback remains conditional. Their gains remain unmeasured until verification.
The implementation has synthetic end-to-end training/export/TTA/reload checks.

```powershell
# Only to reconstruct missing caches; use new unique IDs and update config paths.
.\.venv\Scripts\python.exe -m src.augmentation_cache --config configs/augmented_finetune.yaml --run-id NEW_CACHE_ID --owner "YOUR NAME"
# Requires the completed E031 cache paths in the selected config.
.\.venv\Scripts\python.exe -m src.augmented_finetune --config configs/augmented_finetune.yaml --run-id NEW_AUGMENTED_ID --owner "YOUR NAME"
.\.venv\Scripts\python.exe -m src.augmented_finetune --config configs/manifold_mixup.yaml --run-id NEW_MIXUP_ID --owner "YOUR NAME"
```

Run these large fits sequentially. Each retains epoch0, selects raw/EMA weights
by center validation, then checks fixed center/flip TTA and a fixed equal blend
with E028. No blend search. Outputs include per-epoch history, a standalone
`best.pt`, validation predictions, source snapshots and fresh full-image parity.
Mixed-target training accuracy is a weighted diagnostic. Cache reuse with a
different trainable tail requires explicit pinned-producer opt-in and identical
frozen-prefix/source/split/policy checks. No test data enter fitting.

The conditional deeper fallback (D-E034, not yet measured) moves the cache
boundary before the final six stage2 blocks, allowing those blocks to train too.
Its boundary composition, gradients and complete cache/train/reload path are
tested on synthetic images; it needs fresh caches and more CPU time.

```powershell
.\.venv\Scripts\python.exe -m src.deeper_cache --config configs/deeper_mixup.yaml --run-id NEW_DEEP_CACHE_ID --owner "YOUR NAME"
# Update source.augmentation_cache in a new config to the completed cache above.
.\.venv\Scripts\python.exe -m src.augmented_finetune --config configs/deeper_mixup.yaml --run-id NEW_DEEP_TRAIN_ID --owner "YOUR NAME"
```

## Project layout

| Location | Purpose |
| --- | --- |
| `config.yaml` | Data validation and shared split settings |
| `configs/` | Fixed classical, ResNet-50, and regularization recipes |
| `data/` | Download instructions and ignored local competition files |
| `scripts/` | Data download, validation, and split utilities |
| `splits/` | Shared fitting/validation IDs, class counts, and dataset hashes |
| `src/` | Shared loader, classical/ResNet baselines, regularization, evaluation, prediction |
| `notebooks/` | Populated exploration and classical analysis; no committed outputs |
| `tests/` | Data isolation, mapping, and frozen-encoder checks |
| `docs/DECISIONS.md` | Important choices, rationale, evidence, and tradeoffs |
| `experiments/` | Experiment plan, run records, and validation comparisons |
| `outputs/` | Generated run artifacts, including model weights; ignored by Git |
| `submissions/` | Created when predicting; selected final CSVs go in `final/` |

## Common setup problems

- **Python 3.11 command not found:** install Python 3.11, restart the terminal,
  and repeat the version check. Installing it does not require removing 3.13.
- **Module not found:** activate `.venv` and install the requirements using
  `python -m pip`, so packages go into the selected environment.
- **Kaggle authentication or 403 error:** confirm competition access, accepted
  rules, and a valid token; rerun the download command with `--login`.
- **Missing image paths:** check for an unextracted archive or an extra nested
  directory. Keep `file_path` values unchanged and fix the folder layout.

## Final submission checklist

Submit both Kaggle predictions and a reproducible code package through
[Gradescope](https://www.gradescope.com/courses/1405465/assignments/9021572)
by **December 5, 2026, at 11:59 p.m. Eastern**.

- Include all training/inference code, dependency versions, seeds, and exact run instructions.
- Include the final prediction CSV, Kaggle submission ID or timestamp, team name, and members.
- Include final weights or an instructor-accessible link, with a SHA-256 checksum.
- Record every pretrained-weight and external-code source, validation results,
  experiment summary, AI assistance, and each member's contributions.
- For a repository submission, record the repository URL and exact commit hash.
- Exclude competition images and credentials. Confirm inference from the saved
  weights reproduces the selected prediction CSV.

Use only permitted data and checkpoints: ImageNet-pretrained encoders are allowed;
models trained or fine-tuned on Indoor67, Places, or SUN, external labeled scene
data, and recovering public-source test labels are prohibited. Select models
using local validation. The competition permits five submissions per team per
day and up to two selected final submissions.

## AI assistance

OpenAI Codex assisted with repository ignore rules, environment setup, the
competition download and validation utilities, shared split generation, and
setup documentation, decision records, experiment planning, and baseline
training/evaluation/inference code and checks, regularization experiments, branch integration, the stronger ImageNet backbone screen, and augmented
ConvNeXt GPU handoff code/checks. Spencer authored the original exploration and classical
feature/SVM method; Codex adapted it to the shared loader and reusable module.
See the integration review and run notes for actual execution/contribution records. Team members should
review and understand the code and update this disclosure as work continues.
# Recovering interrupted current-model experiments

## Epoch restart state for future augmented fine-tuning

`src.augmented_finetune` now saves `resume.pt` atomically at epoch zero and after
each complete epoch, separately from its selected inference `best.pt`. It keeps
raw weights, AdamW/scheduler, EMA, shuffle/mixup/global CPU RNG states, history,
and the selected-best checkpoint bytes. The embedded best copy remains coherent
if the next epoch is interrupted during a newer best write. Allow extra disk
space and I/O for this full restart bundle.

To resume a future interrupted run, reserve a new run ID/note and copy its
original configuration. Add top-level `resume_state.path` pointing at the saved
bundle and `resume_state.sha256` with its actual SHA256. Run the usual
`src.augmented_finetune --config ... --run-id ... --owner ...` with that new
configuration. Keep the recipe, source/cache/ensemble inputs and training
software unchanged; mismatches are rejected. `resume_ancestry.json` records the
source state and starting epoch, while `requested_config.json` retains the
requested configuration even when the selected model was saved earlier.

This restores the original schedule from the last complete epoch and can also
repeat only verification when all training epochs had finished. Synthetic
actual-image tests compare epoch0/epoch1/completed-run restarts with uninterrupted
mixup for both suffix boundaries, including optimizer/EMA/RNG equality. No real
deeper-training restart has yet been needed or executed. Historical E034 has no
such bundle and remains a partial-run selected-checkpoint recovery.

## Current experiment status

The explicitly approved E035/E036 continuation uses
`scripts/run_deeper_improvement.ps1`, with status in
`outputs/deeper-improvement.schedule.json`. E035 builds the earlier-prefix
caches; E036 starts only after a current config/source-hashed
`outputs/deeper-training-ready.json` confirms its required model checks.
The current fixed reference is E047 **equal** voting,968/1066, selected before
deeper training. The mixture weight stays50/50; historical E028 results are kept.

`src.augmented_predict` implements the exact verified native, center/flip TTA,
and fixed-reference blend policies. After a run's real verification succeeds,
select `--run-dir`, `--variant center|tta|ensemble`, `--data-dir`, `--output`,
`--cpu-threads` and `--batch-size`. The blend requires the reference manifest,
its SHA256 and mode embedded in that run's selected checkpoint configuration.
Submission IDs follow sample order; existing CSVs are never overwritten.
Neural image-view processing is shared with the training verifier. Synthetic
actual-image tests cover both equal/weighted references, prefix-boundary
training/restart, and sample-order export. Real E036 training and all three
image-based validation checks have now passed; its submission predictor was not
needed because the cheaper E047 equal ensemble retained the best score.

See [next steps](docs/NEXT_STEPS.md) for the planned continuation. Spencer reports
**89.8% test accuracy** for E037, separately from **90.62% local validation**.
The test result is user-reported; no new run or submission was performed to
produce the handoff. Spencer subsequently authorized following the plan; E045
and E046 are now the first resumed candidates (D-R001). E023 and BEiT stay stopped.

Previous stop/export status (2026-12-04, superseded for the documented plan): Spencer requested export of the best verified model
and then stopping. E037's four-member category-weighted ensemble is selected
at966/1066 (90.6191%) validation, tied with the costlier E043 three-crop variant.
S004 exports `submissions/final/E037_category_weighted_S004.csv`. Deeper training,
the384 upgrade/SVM and five-model ensemble are cancelled unstarted. E042 failed
on an obsolete reference path and will not be retried. The commands below are
historical/reproducibility instructions, not an active queue or permission to resume.

After the 2026-12-04 Windows restart, configs/context_recovery.yaml binds the
completed E040 low crop by hash, and configs/mixup_recovery.yaml binds E034's
selected partial-run checkpoint. Recovery keeps the shared split and exact
inference policies. The mixup recovery verifies saved weights; optimizer/EMA
state was not saved, so it does not resume training. Run IDs are single use:

```powershell
.venv/Scripts/python.exe -m src.context_voting evaluate --config configs/context_recovery.yaml --run-id E043-context-recovery-v1 --owner Codex
.venv/Scripts/python.exe -m src.augmented_finetune --config configs/mixup_recovery.yaml --run-id E044-mixup-recovery-v1 --owner Codex
```

`scripts/continue_current_improvements.ps1 -Phase context` runs context recovery
and the predeclared calibrated combination; `-Phase training` verifies mixup,
waits for context results, then runs E035/E036 only while below the target.
These controllers never restart the outstanding backbone screen. Logs are
`outputs/<run-id>.console.log`; failures stop the affected controller.

The conditional same-architecture384 upgrade (D-E041) is run with
`scripts/run_convnext384_upgrade.ps1`. Its updated D-R001 version checks fresh
authorization and configuration hashes, pins the ImageNet-only source including
the weights checksum, and fits E045's frozen head followed by E046's fitting-CV
linear SVM, verifying each on actual images. It does not depend on historical
recovery completion/failure flags. Status is saved in
`outputs/convnext384-resumed.schedule.json`; no other backbone is resumed. Configurations
are `configs/convnext384_frozen.yaml` and `configs/convnext384_svm.yaml`.
For an unattended current pipeline, `scripts/keep_pipeline_awake.ps1 -ControllerPid`
accepts its actual PowerShell controller PID, verifies the command and binds to
its creation time. It requests temporary system activity and releases it when
that controller exits or authorization stops. The display may turn off and
manual sleep remains available; no power-profile setting is changed. See
[Microsoft's API documentation](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setthreadexecutionstate).
Activity is recorded in `outputs/pipeline-awake.status.json`. This helper was
successfully activated for the resumed E045/E046 pipeline; it is not a startup
service or a scheduled task.
Each result requires an actual-image reload comparison. Neural `src.evaluate`
now accepts `--cpu-threads` and `--reference-predictions` for that comparison.
No real E045/E046 gain is measured yet; the outstanding backbone screen stays stopped.

If still below target, E047 adds the verified384 SVM to the four completed E037
members with the same fitting-only category rule:

```powershell
.venv/Scripts/python.exe -m src.category_voting train --config configs/five_model_category.yaml --run-id E047-five-model-category-v1 --owner Codex
.venv/Scripts/python.exe -m src.category_voting verify-images --manifest outputs/E047-five-model-category-v1/manifest.json --output-dir outputs/E047-five-model-category-v1/full-image-recheck --cpu-threads 2 --batch-size 4 --reuse-verified-dirs outputs/E037-four-model-category-v1 outputs/E046-convnext384-svm-v1
```

`refit_saved_classifier: true` clones the saved calibrated single-encoder SVM
recipe and rebuilds calibration indices inside each fitting fold. This preserves
CV-selected scaling/C without reusing full-fitting indices on smaller subsets.
E047 is predeclared and unmeasured until run and image verification finish.
The optional reuse flag requires every member to be covered by unchanged,
previously actual-image-verified checkpoint/output hashes with matching shared
rows/classes. It records reused source hashes and identifies the verification
as composition of existing image outputs. Omitting it runs all images again.
The real E037 reuse check reproduced962equal/966weighted exactly; it is a
verification-policy check, not a new trained-model result.

Verified center-view category ensembles (including E037 and, once verified,
E047) also support submission inference:

```powershell
.venv/Scripts/python.exe -m src.category_voting predict --manifest outputs/E037-four-model-category-v1/manifest.json --output submissions/E037-category-weighted.csv --mode weighted --cpu-threads 2 --batch-size 4
```

This requires the unchanged full-image verification proof and writes one label
per sample-submission ID, in sample order. It refuses to overwrite an existing
CSV and does not upload anything. S004 executed the real E037 pipeline with
CPU6,batch8 and wrote `submissions/final/E037_category_weighted_S004.csv`:
1340 unique sample-ordered rows, valid labels, unchanged source/data hashes.
See `experiments/metrics/S004-E037-category-submission-v1/verification.json`.
Spencer originally requested stopping afterward. The later explicit instruction
to follow NEXT_STEPS reauthorizes its documented candidates; the S004 artifact
remains unchanged, and there is no automatic external submission.

### Completed resumed plan: best model and submission

All documented modeling is complete. E047 equal voting remains best at 968/1,066
(90.81%); E036 center/TTA scores 958/1,066 (89.87%) and its fixed blend ties 968,
so retain the cheaper E047 rule. The 92% target was not reached.

New export: [E047 equal S005 CSV](submissions/final/E047_equal_S005.csv), with
1,340 checked predictions in sample order. [Export verification](experiments/metrics/S005-E047-equal-submission-v1/verification.json)
records unchanged source/model/data/image hashes, preserved S003/S004, no fitting
and no upload. Test accuracy is unknown. All planned jobs have finished; full-data
refit remains a proposal only. See [updated next steps](docs/NEXT_STEPS.md).

### Final all-labeled E047 refit (D-F001)

Spencer explicitly authorized refitting the fixed E047 equal ensemble on all 5,327 labeled images. The existing committed split remains the development reference; former holdout rows are training for this separate final-fit run. No independent validation score is produced. S005 is protected by SHA-256.

Run the refit with:

    .venv/Scripts/python.exe -m src.final_refit train --config configs/e047_final_refit.yaml --run-id F001-E047-all-labeled-v1 --owner Codex

After its verification succeeds, export with:

    .venv/Scripts/python.exe -m src.final_refit predict --config configs/e047_final_refit.yaml --run-dir outputs/F001-E047-all-labeled-v1 --run-id S006-E047-fullfit-v1 --owner Codex --output submissions/final/E047_fullfit_S006.csv

These new run IDs require their pre-run notes and empty output directories. The final-fit module verifies source/cache hashes, sampled image features, saved classifier parity, test-image input hashes and sample order. It retains test features and member probabilities locally. Full-fit performance is unmeasured until the official evaluation; no submission is uploaded.

Final-fit completion: F001 refitted and checked all five members on5,327 labeled rows. Original S006 inference was interrupted; fresh-ID S007 recovery completed. Download [E047 full-fit S007](submissions/final/E047_fullfit_S007.csv),1,340 sample-ordered rows. [Verification](experiments/metrics/S007-E047-fullfit-recovery-v1/verification.json) confirms S005 unchanged,22 differing predictions, no independent validation/test score and no upload. Recovery command used:

    .venv/Scripts/python.exe -m src.final_refit predict --config configs/e047_final_refit.yaml --run-dir outputs/F001-E047-all-labeled-v1 --run-id S007-E047-fullfit-recovery-v1 --owner Codex --output submissions/final/E047_fullfit_S007.csv --reuse-test-features outputs/S006-E047-fullfit-v1

Completed IDs must not be reused. Recovery features require exact source member/class/ID checks and sampled actual-image agreement; classifier probabilities are recomputed. `scripts/run_final_refit_export.ps1` was the one-run detached controller with a temporary activity request that has now been released. It must not be relaunched against completed outputs.

E049 compares a matched linear head and one-hidden-layer MLP on the five frozen E047 feature caches. The recorded command was:

    .venv/Scripts/python.exe -m src.fusion_heads --config configs/e047_fusion_heads.yaml --run-id E049-five-encoder-heads-v1 --owner Codex

For a rerun, reserve a fresh experiment ID and note. The command emits its completion result on exit and records it in the run directory's completion.json. E049 scored 89.59% (linear) and 89.31% (MLP) versus E047's 90.81%, so the MLP did not advance. [Comparison](experiments/metrics/E049-five-encoder-heads-v1/comparison.json).

E050 runs the fixed bookstore/library specialist with an E047 top-two route. Reproduce with a fresh run ID and matching note using the following recorded command as a template.

    .venv/Scripts/python.exe -m src.pair_specialist --config configs/bookstore_library_specialist.yaml --run-id E050-bookstore-library-specialist-v1 --owner Codex

The one-image validation gain and two-image fitting-fold loss did not justify promotion. [Results](experiments/metrics/E050-bookstore-library-specialist-v1/metrics.json).

E051 uses the pinned ConvNeXt V2 Large frozen configuration. For a fresh documented run, use the shared trainer with configs/convnextv2_large_frozen.yaml and a new experiment ID. The one-run controller scripts/run_e051_frozen.ps1 writes the console log and a completion JSON under outputs/. The experiment measures shared validation accuracy. The 95% goal is measured by official test accuracy.

D-E052 extends the E051 frozen run with one fixed classifier and one equal vote. The one-run controller scripts/run_large_followup.ps1 waits for the E051 controller to exit, checks its completion record, runs E052 and E053, and writes outputs/large-followup.completion.json. Starting the controller does not require a polling loop. Keep completed IDs reserved. E053 is a cached validation comparison and needs actual-image inference verification before deployment.

The E053 development ensemble later passed fresh-image verification. The final-refit and export commands were run by scripts/run_large_submission.ps1, with completion reported in outputs/large-submission.completion.json. The verified [S008 submission](submissions/final/E047_plus_Large_S008.csv) contains 1,340 predictions. See [verification](experiments/metrics/S008-large-six-member-submission-v1/verification.json).

E054 uses configs/vit_large_frozen.yaml to extract features. The one-run controller scripts/run_vit_large_pipeline.ps1 waits for training commands to finish, fits the fixed SVM with configs/vit_large_svm.yaml, then runs the replacement comparison using python -m src.large_ensemble_check --vit-replacement. It writes outputs/vit-large-pipeline.completion.json. These are shared-validation experiments. S008 tied S007 at a reported 91.293% official test accuracy.

The fixed seven-member comparison ran with python -m src.seven_member_vote. It can be reproduced after reserving a fresh experiment ID and matching note. The result was 975/1,066 compared with E053's 973 and did not meet the predeclared gate. [Comparison](experiments/metrics/E057-seven-member-equal-v1/metrics.json).

E058 compares native global pooling with a global and 2 by 2 regional representation from the same ConvNeXt V2 Large encoder. The run uses configs/large_spatial_pooling.yaml. For fresh documented runs, use python -m src.spatial_pooling --run-id NEW_ID. For the recorded run, scripts/run_e058_spatial.ps1 published completion under outputs/ and temporarily requested that the system stay awake. Both representations use a single backbone pass per image.

The MaxViT XL pilot sequences E059 through E061 via scripts/run_maxvit_xl_pipeline.ps1 after the 16-image benchmark. The experiment uses configs/maxvit_xl_frozen.yaml and configs/maxvit_xl_svm.yaml. Its controller writes outputs/maxvit-xl-pipeline.completion.json. The final comparison uses python -m src.seven_member_vote --maxvit-xl and the original E053 vote as its control.

E061 reached 979/1,066 and passed the gate. The fresh-image verifier scripts/verify_maxvit_xl.ps1 runs the actual E060 classifier. The final-fit controller scripts/run_maxvit_xl_submission.ps1 waits for its proof, then runs the refit and export subcommands of python -m src.large_final_submission with --maxvit-xl. See the E060 category audit for descriptive strengths and regressions.

E062 tests a larger MaxViT XL vote on examples with a small top-two probability
margin among the other six members. Run `python -m src.uncertainty_vote` with
the saved E047, E052, E053, E060, and E061 artifacts and a fresh run ID and
note. It uses cached features on CPU and writes `selection.json` before
scoring validation. `completion.json` records the outcome. E062 reached
982/1,066 against E061's 979/1,066. `python -m src.uncertainty_vote --export`
applies the passing rule to the verified S009 cache and writes a separate CSV.
Use a fresh export ID and destination when reproducing this export.
[Validation metrics](experiments/metrics/E062-maxvit-xl-uncertainty-v1/metrics.json)
[Export verification](experiments/metrics/S010-maxvit-xl-uncertainty-v1/verification.json)

E063 tests whether the closest labeled images agree on the runner-up when
the fixed E062 vote is close. Run `python -m src.neighbor_vote` with a fresh
run ID and note, the E062 artifacts, and the same frozen CPU caches. The
experiment locks its rule in `selection.json` before validation and writes
`completion.json` at exit. E063 retained E062 because no candidate improved
two fitting folds. [Fitting results](experiments/metrics/E063-dual-encoder-neighbors-v1/selection.json)

`python -m src.kernel_fusion` reproduces the E064 kernel-fusion comparison
with a fresh run ID and note and the E052, E060, and E055 feature artifacts.
The selected blend scored 977/1,066, below E062's 982. The run also saves
E062's reconstructed fitting predictions for selective-view experiments.
[Validation metrics](experiments/metrics/E064-kernel-fusion-v1/metrics.json)

The follow-up modules `src.selective_flip`, `src.member_pooling`,
`src.all_member_kernel`, `src.classwise_pooling`, and `src.top_two_vote`
compare the respective E065, E066, E067, E069, and E072 rules with E062.
Use the saved artifacts named in each run's config and a fresh run ID and
note. E066's `member_fitting_probabilities.npz` contains the aligned seven
fitting-fold vote arrays for the later cached comparisons. These runs did
not advance a candidate over E062.

E068 uses `configs/caformer_b36_frozen.yaml` with the shared trainer and
the benchmarked CAFormer B36 source. The pinned repository revision and
file digests live in `configs/backbone_sources.json`. The loader verifies
them before extracting features.

After E068, use the fixed `configs/caformer_b36_svm.yaml` recipe with
`src.svm_search` and compare using `python -m src.caformer_vote`. E071 did
not pass its validation gate. `python -m src.selective_flip --context`
tests selective long-axis views and `python -m src.classwise_pooling --prune`
tests one-member removal. Reserve fresh IDs and notes for reproductions.

`python -m src.venue_specialist --pairs` evaluates the E077 pair-specific
venue rule. It scored 983/1,066, up from 982/1,066 for E062. The runnable
`python -m src.venue_submission` comparison export uses the verified E077,
E062, S009 and S010 artifacts and the pinned feature caches. Use a fresh
export ID and destination to reproduce it. S011 is a separate comparison
with four labels changed from S010. Spencer reported that it tied S010
at 91.71% on the official test.
[Validation metrics](experiments/metrics/E077-venue-pair-specialists-v1/metrics.json)
[Export verification](experiments/metrics/S011-venue-pair-comparison-v1/verification.json)

The follow-up comparisons `python -m src.venue_specialist --expand-pairs`,
`python -m src.kernel_agreement`, and `python -m src.selective_flip --wide-frame`
reproduce E081, E082, and E083 with fresh run IDs and the same input caches.
None qualified for a new submission.

`scripts/run_swin_large_pipeline.ps1` benchmarks the verified offline Swin
Large source, then runs E078, E079, and E080 sequentially and writes a
completion record. Its inputs are `configs/swin_large_frozen.yaml`,
`configs/swin_large_svm.yaml`, and the pinned hub snapshot in the configured
workspace cache. E080 scored 981/1,066. `python -m src.new_member_agreement`
uses the E071 and E080 fitting probabilities for E084, which scored 982/1,066.
Use fresh run IDs and notes to reproduce the pipeline.
[Swin vote](experiments/metrics/E080-swin-large-complement-v1/metrics.json)
[Joint vote](experiments/metrics/E084-swin-caformer-close-vote-v1/metrics.json)

`python -m src.high_resolution_vote` evaluates E085 from the existing
ConvNeXt checkpoints and fitting votes. It extracts the 384-pixel views
for the eligible fitting rows. The tested rules changed no fitting labels
and no new submission was selected.
[Fitting results](experiments/metrics/E085-high-resolution-close-vote-v1/selection.json)

`python -m src.shrunk_class_vote` and `python -m src.shrunk_class_vote --bagged`
run the E086 and E090 class-distribution comparisons. Use
`python -m src.supervised_feature_vote` for E091 and
`python -m src.venue_third_vote` for E092. Reserve fresh run IDs and notes
for reproductions. None of these rules improved on E077.

`scripts/run_dino_small_pipeline.ps1` benchmarks the pinned offline DINO
feature source, then runs E087, E088, and E089 and records completion.
`python -m src.dino_venue_overlay` measures the fixed DINO vote while
preserving the venue rule. `python -m src.venue_specialist --spatial-pairs`
reproduces E095 from the verified E058 region cache. These comparisons did
not exceed E077. Use fresh IDs and notes for reproductions.
[DINO overlay](experiments/metrics/E093-dino-venue-overlay-v1/metrics.json)
[Spatial pairs](experiments/metrics/E095-spatial-pair-expansion-v1/metrics.json)

`python -m src.large_svm_tuning` uses the verified E052 and E060 bundles and
three existing fitting folds to compare alternatives to the fixed C=1.
No E094 candidate qualified, and the run reproduced E077 at validation.
[Fitting results](experiments/metrics/E094-large-svm-regularization-v1/selection.json)

The MaxViT XL trial produced a verified [S009 submission](submissions/final/E047_plus_MaxViT_XL_S009.csv). The final model uses all 5,327 labeled images for each classifier. It changes 15 labels versus S008. See [verification](experiments/metrics/S009-maxvit-xl-seven-member-v1/verification.json).

## Upstream representation and confirmation runs

## Additional representation and confirmation commands

```bash
python -m src.confirm_views --suite-dir outputs/E017-E019-views-v1 --owner "YOUR NAME" --device mps
python -m src.train --config configs/convnextv2_published384_frozen.yaml --run-id E021-convnextv2-frozen-v1 --owner "YOUR NAME" --device mps
```

These use reserved notes/IDs and new output paths. Confirmation uses a new
seed 1337 split stored under its output directory, freshly fitted heads and epoch
counts locked before confirmation. It runs only if the original +5-image threshold
is met. ConvNeXt V2 is a separate ImageNet-only pretrained setup with published
384-pixel full-image squash inputs. No test inference occurs in these commands.

## December 3 accuracy experiments and S003 candidate

| Recipe | Original validation (1,066) | Fresh-head confirmation (1,066) |
| --- | --- | --- |
| Original ConvNeXt Base, one view | 947 (88.84%) | 939 (88.09%) |
| Augmented frozen head, ten views | 957 (89.77%) | 945 (88.65%) |
| ConvNeXt V2 Base, 384 squash, one view | 964 (90.43%) | 944 (88.56%) |

Confirmation uses the fixed seed1337 assignment with fresh heads and locked
epochs. Gains are modest and uncertain; these overlapping training-data splits
are not independent final tests. S002's user-reported public score is 0.88805.
See E017–E022 run notes and compact metrics for negative conditions, sources,
per-image comparisons and checks. Frozen ImageNet V2 changes representation and
preprocessing together; no scene-pretrained model or external labels are used.

The predeclared selection rule chooses V2 for S003. Its head is initialized fresh
and fitted for 27 epochs on all 5,327 supplied labels. The encoder stays frozen.
**This all-data refit has no new validation score.** S002 and the existing exact
teammate model bundle stay unchanged.

To regenerate the S003 CSV from the exact privately shared S003 weights:

```bash
python -m src.predict --checkpoint outputs/S003-refit-v1/best.pt --output submissions/convnext_S003_reproduced.csv --device auto --batch-size 8
```

Weights and images are not on GitHub. Obtain the checkpoint privately from Jason,
verify its checksum in `experiments/metrics/S003-refit-v1/submission_metadata.json`,
and download the course data following the setup instructions above. Choose a
new output path; prediction commands preserve existing files. CUDA inference
remains unverified here; the submitted CSV was generated on Mac MPS. Exact labels
must match the recorded CSV; investigate any platform differences before claiming
reproduction. The candidate is `submissions/final/convnext_S003.csv`; the metadata
records its SHA256, weights, code commit, and inference command. Nothing is
automatically uploaded to Kaggle. Coordinate the team's daily submission quota.

For retraining, use `src.train` with `configs/convnextv2_published384_frozen.yaml`, then
`src.refit` with that run's checkpoint and feature cache. Reserve a new run ID
and note for each command following `experiments/README.md`; the historical
E021/S003 IDs are already in the registry and cannot be reused. The S003 metadata
retains the original commands and source commits. Stochastic retraining need
not reproduce exact weights;
the exact submitted weights must reproduce predictions. Read the S003 note for
the selection rule and full lineage. Include weights (or an accessible link),
their checksum, the selected CSV and Kaggle submission ID in the Gradescope package.

Codex implemented and ran these view, fresh-head confirmation, V2 and final-data
refit experiments under Jason's direction. Team members must review the methods
and update their actual contribution records.


## Further experiments — battery interruption

E023 tested four nonlinear/fused-feature SVMs; all regressed (89.59–89.87%)
against V2 linear90.43%. The conditional confirmation was skipped.
E025 V2 full fine-tuning is implemented in `src.adapt` using
`configs/convnextv2_finetune.yaml`:224 training crops,384 squash validation,
matched head-only control,three fixed epochs. Real-image Mac diagnostics and
saved-weight reload checks passed; CUDA remains unverified.

The full suite was deliberately stopped for battery after control epoch1
(89.12%); full treatment has not started. No new accuracy gain or replacement
CSV. S003 remains the current candidate. Read its E025 note before restarting.
Use a new suite ID and corresponding pre-run note; incomplete outputs are retained.
The required parent is the validation-safe E021 checkpoint (SHA256 in config),
which Jason must share privately. Do not use all-data S003 for a validation
experiment or use the S002 installer to overwrite a different checkpoint.


## Final V2/S010 check — December5

Retain **S010** (`submissions/final/E047_MaxViT_XL_uncertainty_S010.csv`).
The fixed20% and50% V2 blends scored974/1066 and969/1066, below S010982/1066.
The fitting-selected V2 SVM also regressed (957 versus964 for the original head).
No new candidate was exported or uploaded. Notes E099-jz and E100-jz retain all
results, source hashes, limitations and checks.

To verify S010 from Spencer's privately shared saved member scores:

```bash
python scripts/verify_s010_scores.py --members /path/to/member_probabilities.npz --data-dir /path/to/course-data
```

The data directory contains classes.csv,test.csv,sample_submission.csv. No image
access or GPU is needed. Choose a new `--output-dir` if the default exists.
The command checks the pinned archive and reproduces every selected label.
Its ignored output includes the exact original Windows CSV bytes, SHA256
`242144a0db85a723205c7b7f729770bc692b92e4e3bac5b3a6d544dc0133f2cb`.
The committed Git CSV has LF line endings, SHA256
`019ef87ec469b2874870386461aaf194b1004ca4ad02e554f4a23621f12a3d24`,
with identical labels. This score replay does not replace the final weights
and image-inference code required for Gradescope. Include the selected file's
actual checksum, Kaggle submission ID, model assets and source commit.

`python scripts/share_s010_scores.py` packages the two required private score
files on the machine that generated them; it includes no images or weights.
The real transfer, fixed blends and score reconstruction have run. Seven
focused checks passed; the broader suite has three documented failures in
unchanged code/notebook artifacts, detailed in the E100 note. Codex implemented,
executed and documented this check under Jason's direction.


## Final S010 handoff

Use [the final handoff](docs/FINAL_S010_HANDOFF.md) for the selected CSV,
verified checksums, score-reconstruction command and remaining Gradescope assets.
The final reproducibility cleanup resolved the three earlier check failures;
**all92 tests pass**. Notebook source cells, model weights and selected CSVs
are unchanged. Private final weights must still be supplied by the team.


## Last calibration and adaptation check

E101 fitted V2 temperature1.1593 using fitting-only OOF predictions. OOF NLL
improved, but the fixed20% V2/S010 blend still scored974/1066 versus S010982.
E102 completed one fixed full-network V2 epoch (separate from the interrupted
three-epoch plan), scoring940/1066 versus parent964 and matched head-only950.
All actual input hashes/steps match the control; independent saved-weight replay
reproduced every validation label. Neither candidate was promoted or exported.
Keep S010. See E101/E102 notes for provenance, execution caveats and AI assistance.
