# E018-cpu-profile-v1

Date: 2026-12-03. Decision: D-E018. Status: predeclared timing experiment.
User clarified target is approximately five percentage points above 88.84%,
with only this CPU machine available for a few hours. This is a stretch goal,
not a measured or promised gain. Codex profiles at Spencer's request.

Measure one untimed/warmup and two timed full-network AdamW updates from the
independent frozen ConvNeXt control on the first four committed fitting records.
224px moderate random crop, flip and mild color jitter; label smoothing .1;
encoder lr1e-5, head lr1e-4, weight decay .05, eight CPU threads. Validation is
never fitted. Discard benchmark weights and do not report an accuracy score.
Keep IDs, source snapshot, raw step times and runtime estimate. Concurrent
E015/E017 jobs may inflate timing; exclude decode/validation/I/O from the training
estimate and state these limitations. Use timing only to choose feasible work.

No full-network epoch count is selected by this benchmark. Under the few-hour
constraint, also prepare a separate predeclared feature-fusion comparison using
the already-extracting ConvNeXt/DeiT features; no new encoder search.

## Measured timing outcome

Completed and discarded benchmark weights. Warmup step 6.880s; timed steps
5.639763s and 4.449021s, mean 5.044392s for batch4 at 224px. This projects
89.622 training-only minutes per 4,261-image epoch under concurrent E015/E017
load, excluding decode, validation and checkpoint I/O. Two timed steps are a
small contended timing sample, not a dedicated-machine performance claim.
No validation images were fitted and no accuracy was measured. Keep the
feature-level fusion candidate as the next bounded CPU-budget comparison.
