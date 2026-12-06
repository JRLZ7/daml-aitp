# E062 MaxViT XL uncertainty-weighted vote

D-E062. E061 is the equal-vote control. Increase MaxViT XL's weight only when
the six previous members have a small top-two probability margin. Select from
the fixed grid using fitting folds and test the selected rule once on shared
validation. A passing rule may be applied to S009's cached predictions with
the same classifiers. Spencer scoped the experiment and Codex implements and
runs it.

Completed in 3.61 minutes on CPU. A 0.20 margin and a 20% MaxViT XL weight
added two correct fitting predictions with fold gains of -1, +2 and +1.
On shared validation it fixed five errors and introduced two, increasing
accuracy from 979/1,066 (91.84%) to 982/1,066 (92.12%). The descriptive
paired bootstrap interval spans zero. The predeclared gate passed and the
selected rule advanced to S010.
[Fitting selection](../metrics/E062-maxvit-xl-uncertainty-v1/selection.json)
[Validation metrics](../metrics/E062-maxvit-xl-uncertainty-v1/metrics.json)
