# E050 bookstore/library specialist

Spencer requested this pilot on 2026-12-05. Codex runs one L2-regularized logistic
classifier with C=1 on the five per-image normalized feature blocks. Training
uses only bookstore and library labels within each saved E047 fitting fold.
Route images whose two leading E047 classes are bookstore and library. Preserve
the vote outside that route and evaluate every routed image. Freeze the recipe
before scoring the shared validation set. The prior audit examined this split,
so its result is descriptive. Keep the existing submission. Reconsider only if
fitting improvements recur across folds and validation improves overall.

Completed. Across fitting folds the specialist routed 76 images, changed 4, fixed 1 and regressed 3, for a net loss of 2. Two routed fitting images belonged to other classes, and neither prediction changed. Shared validation routed 17, changed 5, fixed 3 and regressed 2, taking E047 from 968 to 969 correct out of 1,066 (90.90%). All routed validation images belonged to the pair. The saved model reproduced the probabilities exactly. The fitting results and one-image validation gain do not justify a refit or submission. Codex executed and verified the experiment.
