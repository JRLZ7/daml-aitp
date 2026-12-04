# E026-finetuned-linear-svm-search-v1

Pre-run note, 2026-12-03. D-E025. Owner Codex at Spencer's explicit request.
Use new E025 fine-tuned encoder features, bound to E015's exact saved checkpoint.
Repeat E024 settings: C 0.03/0.1/0.3/1/3/10/30, no/balanced weights,
no extra scaling or StandardScaler then L2; three fitting-only stratified folds,
seed 42, select pooled CV accuracy then smaller C/no extra scaling/no weights,
exclude unconverged candidates. Calibrate selected pipeline fitting-only, evaluate
main validation once and verify bundle on full images. Compare E020 951/1066 and
E024 950/1066; preserve both. CV is conditional on an encoder trained on all fitting
labels, and E015 selected its epoch on this main validation: no independent or
unbiased end-to-end estimate is claimed. No test fitting/inference. Resume E023
after verification, as requested. No presumed improvement.
