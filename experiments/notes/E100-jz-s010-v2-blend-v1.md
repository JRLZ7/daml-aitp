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

## Outcome — 2026-12-05

Jason supplied the actual E062 validation CSV, metrics/selection, and pinned
S009 member archive. ArchiveSHA256 exactly matches recorded4f398abe...758c.
Metadata matches tracked E062; all shared IDs, labels and67 class columns match.
Source50a673f, clean at run launch. Codex executed, not inferred teammate credit.

20% V2:974/1066 (91.3696%), corrected5 and regressed13 versus S010982.
50% V2:969/1066 (90.9006%), corrected19 and regressed32. Both fail +3 gate.
Independent arithmetic reconstructs all1066 saved labels for each condition.
Do not promote or expand the grid; retain S010. No new test model inference,
blend export, Kaggle upload or test-score claim.

Independently reconstructed S010 from pinned7-member1340-row test scores,
fixed20% MaxViT weight on six-member margin<=.2. All1340 labels match, including
75 active rows. Original WindowsCRLF bytes reproduce recorded SHA256
242144a0db85a723205c7b7f729770bc692b92e4e3bac5b3a6d544dc0133f2cb.
Git LF bytes hash019ef87ec469b2874870386461aaf194b1004ca4ad02e554f4a23621f12a3d24;
only line endings differ. Cached-score reconstruction is not fresh image/weight
inference. Reusable script and compact proof retained.

Seven focused tests pass (five blend/transfer and two SVM selection). Full suite
ran92 tests: two failures plus one error in unchanged tests/source.
- test_ensemble_finetune: SmallSceneClassifier fixture lacks pretrained_backbone
  used by the merged timm input_policy.
- test_multifeature_svm: max6.87e-9 probability difference exceeds1e-12 tolerance.
- test_notebooks: committed notebook01 contains generated outputs.
No blanket all-tests-pass claim or unrelated notebook edits.

## Final verification cleanup

At Jason's subsequent final-push request, repaired the three reproducibility
check issues: miniature model fixture now implements the established backbone
API; image-feature float32 checks require exact labels and1e-7 probabilities;
generated notebook outputs cleared with source cells unchanged. Production model
code, weights and selected CSVs unchanged. Full92-test suite now passes. This
supersedes the unresolved-test status above without rewriting the historical run.
