# E029-discriminant-stacking-v1

Pre-run note, 2026-12-03. D-E029. Owner Codex at Spencer's explicit request.
Use E028's three frozen-backbone models as probability features, fitting from its
fitting-only outer-OOF predictions. Drop last class per member, preserving member
and class order. Fixed StandardScaler+shrinkage LDA and StandardScaler+PCA20+QDA
(reg_param .5), no search. Fit scalers/PCA/models on fitting only; evaluate both
on main-validation member outputs. Compare matched E028 equal/weighted baselines.
Bind bundles to OOF/source/checkpoint hashes; verify on E028's fresh full-image
member outputs and joblib round-trip. Preserve class and ID order, no test fitting
or inference, no independent test claim. Resume E023 after requested ensemble
work. No assumed gain.

## Completed outcome

Both fixed methods converged without warnings. LDA951/1066 (89.2120%); QDA938/1066 (87.9925%); neither beat E028 weighted958. Both bundles round-trip exactly and reproduce all validation labels on the SHA-verified fresh full-image member outputs. Individual verification files record probability differences and source hashes. No parameter search or test data. Codex implemented, fitted and verified.
