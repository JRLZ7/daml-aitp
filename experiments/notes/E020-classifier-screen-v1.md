# E020-classifier-screen-v1

Date: 2026-12-03. Decision: D-E020. Status: predeclared before classifier scores.
User explicitly requested several different models, including SVM, to find a
better classifier. Codex implements/executes in Spencer's checkout under the
existing few-hour CPU budget. No contribution by another member is inferred.

Earlier E010 SVM used RGB thumbnails/histograms (8.35%); these are new classifiers
on the verified independent frozen ConvNeXt's 1024-dimensional ImageNet features.
Reuse cached features, committed split, class order and source checkpoint. Unit
L2 normalization is per image and fits no statistics. No new encoder downloads,
image views, test fitting, test-label inspection or extra architecture trials.

Exactly six fixed candidates, no post-result grid expansion:

- LinearSVC C=1, dual=auto, max_iter10000, random_state42.
- RBF SVC C=10, gamma=scale, cache_size512MB, random_state42.
- RidgeClassifier alpha=1, solver=auto.
- ExtraTreesClassifier 200 trees, sqrt features, min_samples_leaf2, seed42, one job.
- Cosine brute-force distance-weighted KNN k=5 and k=15, one job.

For the three margin models, use sigmoid CalibratedClassifierCV with a shuffled
stratified 3-fold split entirely within fitting IDs, seed42, ensemble=False and
one job. Final bases fit the full fitting partition; calibration uses fitting-only
out-of-fold scores. Retain fold IDs and validate no shared validation IDs enter
calibration. This produces real model probabilities; do not call arbitrary
softmaxed margins calibrated confidence. Primary scores describe these calibrated
recipes, not the uncalibrated decision functions. Bound BLAS to two CPU threads.

Save every result, convergence warnings, fit time, fitting/validation accuracy,
validation log loss, probabilities, paired changes against the frozen control,
and joblib round-trip parity. Select accuracy, then lower log loss, then the
declared candidate order. Export each head plus one selected bundle embedding
the immutable encoder checkpoint for offline full-image inference. Verify the
selected bundle on all validation images before claiming reload reproduction.
Keep failed runs. Child IDs are suite ID plus each model name. Source experiment
notes remain unchanged; add this suite's new rows independently.

Compare with frozen 947/1066 and the actual final E015 fine-tuned score once it
finishes (best observed at declaration: epoch5, 951/1066=89.2120%). A +5-point
gain remains an ambitious target, not a promised outcome.

## Completed outcome - 2026-12-03

Completed six fixed classifiers: calibrated linear SVM 951/1066 (89.2120%), RBF SVM 925, ridge 944, ExtraTrees 901, cosine KNN5 902, KNN15 900. No convergence warnings. Calibration used fitting-only three-fold partitions. The selected linear-SVM standalone bundle reproduces all full-image predictions and probabilities exactly. Codex implemented, executed and verified at Spencer's request. It ties E015 fine-tuning and falls short of a five-point improvement. Local comparison.csv, selection.json and verification.json contain evidence.

