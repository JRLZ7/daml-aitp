# E019-feature-fusion-v1

Date: 2026-12-03. Decision: D-E019. Status: predeclared; no fusion scores seen.
User seeks approximately +5 percentage points with CPU-only compute for a few
hours. Codex implements/runs a bounded feature-level comparison under that request.

Use frozen ConvNeXt features from E015's independent frozen control and frozen
DeiT features from E017, once E017 completes. Same committed fitting/validation
IDs, labels and class order. Reorder caches explicitly by shared IDs; reject
duplicates, mismatched labels, class lists, metadata, source policies and nonfinite
features. Normalize each image's feature block to unit L2 norm without fitting
any statistics, then concatenate the two blocks.

Compare ConvNeXt-only normalized features and joint normalized features, each
with multinomial L2 LogisticRegression, C=[1,10,100], lbfgs, max_iter2000,
tol1e-4, seed42, CPU threads4. This is exactly six fits; no further grid extension.
Select each representation's best by validation accuracy, then lower log loss,
then smaller C. Record all candidates, warnings, iterations, fitting/validation
scores, full probabilities and exported-head parity. Rows use unique suffixes
`-control-C1`, `-fusion-C1`, etc. Retain the normalized single-backbone control so
that any result is not attributed solely to adding a backbone when the head and
normalization also changed from E013.

Save the selected fused model as one standalone Torch artifact containing both
locally trained source checkpoints, their exact deterministic transforms, class
order, per-block normalization and float64 linear coefficients. Use the shared
SceneDataset separately for each encoder's published input policy during reload
and inference. Validate fused full-image predictions against cached predictions.
No test fitting or image inspection. Test inference is only performed if requested.
The +5-point target is ambitious and is not promised by this experiment.

## Completed outcome - 2026-12-03

Completed all six fixed fits without convergence warnings. Control C=1/10/100 scored 935/946/947 correct; fusion C=1/10/100 scored 934/944/948, each out of 1066. Selected C=100 in both representations. Fusion 88.9306% beats its matched control by one example but trails E015 fine-tuning and E020 SVM (951). Full-image reload matches every label; maximum probability difference 7.4434e-7. Codex implemented, executed and verified; no test fitting/inference. Local comparison.csv, selection.json and verification.json contain evidence.

