# E054 ViT Large frozen encoder

2026-12-05. Spencer reported an S008 test tie and requested an improvement.
Codex runs the independently pinned ImageNet AugReg Large model at 224 pixels.
Use the committed split and frozen-head AdamW recipe. Compare with the prior
ViT Base head and capture cached fitting and validation features for E055.

Completed with 923/1,066 (86.59%), four fewer correct predictions than the existing ViT Base. Downloaded source files matched the pinned hashes.
