# E014-equal-ensemble-v3

Date: 2026-12-03. Decision: D-E014; D-E017. Status: predeclared.
Codex executes under Spencer's instruction to implement the plan.

Evaluate equal (50/50) probability averaging of the two independently trained
local frozen models: E015-convnext-independent-v1-control and
E017-deit3-independent-v1. Same committed split and class order; full distributions,
ID/label validation, exact input hashes, accuracy/log loss and paired errors.
No calibration or weight search. First member is the ConvNeXt reference.
Run regardless of the individual DeiT result; do not choose partners using the
ensemble score. These are local reproductions, not Jason's unavailable files.
Retain the failed v1/v2 attempts. No test inference or upload.

## Completed outcome - 2026-12-03

Completed the predeclared equal-weight average: 940/1066 (88.1801%), correcting 26 and regressing 33 relative to the 947/1066 ConvNeXt control. This regressed accuracy; no weight search or test inference. Codex executed the comparison. Local metrics.json and comparison.json preserve input hashes and evidence.

