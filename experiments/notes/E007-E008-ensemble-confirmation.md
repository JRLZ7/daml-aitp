# E007/E008 ensemble confirmation

Codex runs this experiment for Jason. On the shared development split, averaging the E001 and E004 softmax vectors gave 845/1,066 versus 829/1,066 for center crop. Lock equal weights and the original class order before generating confirmation outcomes.

Sort the original 4,261 fitting IDs and draw 1,066 with sklearn stratification and random_state=2027. These validation IDs must be disjoint from the original validation IDs. Refit on the complement among all 5,327 labeled images, including the old validation rows. This is an internal resplit of previously available labeled data. The course test set is excluded.

Reuse deterministic per-image features from the original frozen ImageNet encoder. Verify source, class order, ID/label alignment and split metadata, discard the two previously fitted heads, and reproduce the original seed-42 AdamW head recipe. Lock the development-selected epochs (30 center, 16 whole), minibatch 128, lr 0.001, weight decay 0.0001 and CPU threads 4. Save new checkpoints. Reload both and evaluate on real confirmation images, checking predictions against cached-feature inference. Compute the arithmetic mean of the two probability vectors aligned by ID and class.

Primary comparison: number correct for the ensemble minus center crop. Compare whole alone as secondary. A positive difference repeats the direction. Promote the recipe as a stronger candidate if the paired 95% bootstrap lower bound versus center also exceeds zero (2,000 resamples, seed 42). Otherwise keep the verified single-model fallback and report the estimate as inconclusive or unfavorable. Save all paired predictions, split IDs and hashes. No weight search, extra split selection or test submission.

Center crop 819/1,066, whole image 828/1,066, equal average 846/1,066. The ensemble corrected 37 and regressed on 10 versus center crop (+2.53 percentage points; descriptive 95% interval +1.31 to +3.85). The fixed ensemble met the promotion rule and is the preferred recipe for final submission preparation.

Each source encoder matched all 318 corresponding official pretrained tensors. The refitted checkpoints reproduced all cached-feature predicted labels from images. Codex planned, executed, and checked the comparison. Reproduce with python -m src.confirm_ensemble --output outputs/FRESH_RUN_ID using the two source caches and checkpoints specified in the runner. Compact split and paired outcomes are in experiments/metrics/E007-E008-confirm-s2027/.
