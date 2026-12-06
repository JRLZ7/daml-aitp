# E096 Targeted ConvNeXt last-block adaptation

D-E096. Preserve E077's venue decisions and adapt the last block of the
unchanged E051 encoder using only fitting images from 16 audited labels.
Compare with the matched frozen head using the committed fitting folds.
Spencer set a one-hour budget, and Codex benchmarks, implements, and runs
the experiment.

The cache stored 1,030 fitting rows including all 1,024 labeled specialist
examples. The strongest adapted rule gained one fitting hit, while the
frozen control gained two. Neither passed fitting selection. E077 was
reproduced at 983/1,066. [Benchmark](../metrics/E096-targeted-last-block-v1/benchmark.json)
[Fitting results](../metrics/E096-targeted-last-block-v1/selection.json)
