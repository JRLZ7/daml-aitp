# E100 JZ — S010 and V2 probability blend

2026-12-05, predeclared before any blend scores. Codex at Jason request.
S010 development probabilities are E062 on the shared1066 validation rows.
Our development member is exact E021 (964 correct), never S003 all-labeled weights.
Test exactly weights .2 and .5 for V2, complement for S010. Select highest correct
count, tie lower V2 weight. Require at least3 net correct over E062982 to consider
a candidate. No wider weight search or per-class rules. Record all paired outcomes.
Missing Spencer probability arrays currently block execution; not a measured run.

For any candidate export, reconstruct S010 exactly from its seven S009 member
arrays and fixed E062 rule, verify pinned SHA256 and original S010 labels, then
blend with full-data S003 V2 test probabilities using the selected weight.
Keep development and all-labeled model roles separate. Validate all IDs, classes,
finite distributions, CSV order and source hashes. Never use final label CSVs as
substitutes for probabilities or recover answers. No Kaggle upload. Source assets
remain private within team. Existing code/weights/package must reproduce export;
no new validation score exists for the full-data models.
