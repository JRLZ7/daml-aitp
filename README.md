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
python -m src.adapt --config configs/convnext_finetune.yaml --suite-id E016-YOURNAME-smoke-v1 --owner "YOUR NAME" --device cuda --smoke
```

For the full run, first copy the E016 pre-run note to match your new suite ID,
record owner/settings and commit it. Then:

```bash
python -m src.adapt --config configs/convnext_finetune.yaml --suite-id E016-YOURNAME-cuda-v1 --owner "YOUR NAME" --device cuda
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

## Additional representation and confirmation commands

```bash
python -m src.confirm_views --suite-dir outputs/E017-E019-views-v1 --owner "YOUR NAME" --device mps
python -m src.train --config configs/convnextv2_frozen.yaml --run-id E021-convnextv2-frozen-v1 --owner "YOUR NAME" --device mps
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

For retraining, use `src.train` with `configs/convnextv2_frozen.yaml`, then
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
