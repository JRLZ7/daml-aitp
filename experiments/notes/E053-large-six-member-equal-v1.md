# E053 six-member equal-voting comparison

D-E052. Codex checks whether the E052 SVM complements the five E047 members.
Use one fixed rule with one sixth weight per member. For fitting evidence,
refit the fixed E052 recipe within every E047 fitting fold and calibrate within
that fold's training partition. Compare against E047's equal vote across all
held-out fitting rows and on the unchanged validation split. Keep S007 as the
test benchmark. Advance only if at least two fitting folds improve, aggregate
fitting accuracy improves and validation correct count reaches at least 973.
Any advancing result still needs saved-model image inference verification.

Cached evaluation completed with 973/1,066 (91.28%), five more correct than E047. It corrected eight errors and regressed three. Outer fitting gains were 5, 17 and 6, for 28 additional correct predictions. The gate passed. Shared validation has been reused and the descriptive paired interval includes zero. Fresh-image verification is in progress.

Fresh Large-member predictions reproduced all 1,066 validation labels with maximum probability difference 5.55e-17. Recombining those outputs with the verified E047 vote reproduced all 973 correct predictions.
