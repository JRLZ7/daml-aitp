# E058 spatial pooling on ConvNeXt V2 Large

2026-12-05. Spencer requested this CPU experiment. Codex runs a matched probe of
the existing global feature versus global plus four region features. Use the
verified E051 encoder, official 288-pixel preprocessing, the committed split
and the E052 SVM recipe. Use one backbone pass per image for both variants.
Compare replacement of E052 in the six-way equal vote against E053. Advance
only with positive aggregate fitting gain, wins in at least two folds and at
least 978 correct shared validation images. The validation split has been reused.

Completed. Native global features match E051 exactly across both splits. The spatial SVM scored 958/1,066 versus 964 for the global SVM. The spatial six-way vote scored 972/1,066 versus E053's 973, fixing zero and regressing one. The fitting vote lost one example and tied twice. The spatial classifier did not correct any of the 40 shared validation errors. Serialization was exact and the fixed gate failed. No refit or submission was made.
