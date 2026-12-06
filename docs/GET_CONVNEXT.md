# Get our exact trained ConvNeXt model

**No retraining needed.** This installs the same 67-class ConvNeXt-Base weights
used for our S002 submission and the parent for the GPU fine-tuning experiment.

Use the latest `codex/convnext-augmented-finetune` code ([PR6](https://github.com/JRLZ7/daml-aitp/pull/6)),
or main after it is merged. Existing project setup instructions are in the README.

## Teammate: two steps

1. Get **convnext_S002.zip** from Jason through your private team share and save
   it in Downloads. Keep the ZIP as-is; no manual extraction is needed.
2. In the project folder, run:

```bash
python scripts/convnext_model.py install
```

Done. It automatically finds the file in Downloads, verifies its exact bytes,
and installs it at `outputs/E013-convnext-frozen-v1/best.pt`.
It also recognizes Safari's automatically extracted Downloads/convnext_S002/best.pt.
The installer itself uses only Python's standard library.

If you saved it elsewhere, provide the path (Windows/macOS/Linux):

```bash
python scripts/convnext_model.py install "PATH/TO/convnext_S002.zip"
```

An existing correct copy is accepted; an existing different model is left alone.
The original raw best.pt file also works as the install argument.

Use the project Python 3.11 environment and README dependencies to load/train the
model. For NVIDIA training, follow [GPU setup and run commands](GPU_HANDOFF.md).
The smoke command there now works without editing model paths or checksums.

## Jason: file to send

The prepared file is `outputs/team-share/convnext_S002.zip` (about 351MB).
Send it through a private team share, such as restricted Drive, AirDrop or USB.
It has not been uploaded automatically. It contains best.pt, a model manifest
and short instructions; no competition images or credentials.

To recreate the bundle in a fresh location:

```bash
python scripts/convnext_model.py pack --output outputs/team-share/convnext_S002_copy.zip
```

The weights and bundle stay outside Git. GitHub contains code/instructions;
getting only ImageNet pretrained weights or rerunning training would not deliver
the same fitted scene classifier. The checkpoint SHA256 is pinned in the
installer and verified during packaging and installation.

If you need a fresh copy of the code without switching an existing checkout:

```bash
git clone --branch codex/convnext-augmented-finetune https://github.com/JRLZ7/daml-aitp.git daml-aitp-gpu
cd daml-aitp-gpu
```

Then run the install command above.
