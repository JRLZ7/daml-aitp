# E002 Windows ResNet-50 final-block comparison

Codex runs the predeclared E002 protocol in experiments/PLAN.md at Jason's request.
The reference is E001-windows-20261121-152744, SHA-256 c47c5147165633bd63ddb519389e5bf3b13ece30bc0d77a7c35e5909827e7209.
Source weights are ResNet50_Weights.IMAGENET1K_V2. Hypothesis: adapting layer4 improves on the frozen E001 model and on a head-only continuation. Use the same committed split, class order and deterministic E001 transforms throughout. Save and reload each arm and compare validation predictions by ID. Use fixed final-epoch weights. Seed 43 is conditional on a primary gain. Decision D013.

## Measured outcome

- Seed 42, layer4: 824/1066 (77.30%); 27 corrections and 32 regressions relative to E001. Paired 95% descriptive interval [-1.88, 0.94] percentage points.
- Seed 42, head_only: 829/1066 (77.77%); 0 corrections and 0 regressions relative to E001. Paired 95% descriptive interval [0.00, 0.00] percentage points.
- Final block versus head-only at seed 42: 27 corrections, 32 regressions. Both saved models passed reload and changed-parameter checks. Combined training and evaluation took 7.11 minutes.

Retain E001 as the submission fallback. Seed 43 was conditional on a primary gain and was not triggered.

These outcomes apply to the specified single epoch and learning rate. Codex planned, implemented, ran and checked the comparison. Runtime was measured jointly for the two arms.
