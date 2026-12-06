# E063 Dual-encoder neighbor agreement

D-E063. Compare a runner-up override against the fixed E062 uncertainty-weighted
vote. Use the E052 and E060 raw encoder caches. Fit nothing on the scored
fold, lock the rule from the three fitting folds, and require four more
correct than E062 on validation for a local export. Spencer requested the run
and Codex implements and executes it.

Completed in 3.57 minutes on CPU. The fitting folds contained 146 predictions
within the widest margin. The best rules corrected one image in the same
fold. The widest four-of-five rule changed six predictions, fixed two
errors, and introduced two. No rule met the two-fold gate. The shared
validation control reproduced all E062 decisions and scored 982/1,066
(92.12%). S010 remains the best reported submission at 91.71%.
[Fitting results](../metrics/E063-dual-encoder-neighbors-v1/selection.json)
[Validation metrics](../metrics/E063-dual-encoder-neighbors-v1/metrics.json)
