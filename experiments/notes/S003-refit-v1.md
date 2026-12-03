# S003 — locked final-data refit and submission candidate

Date: 2026-12-03. Decision D-S003. Status: predeclared, not yet executed.
Jason requested continued work to improve competition accuracy. After the current
validation comparisons, prepare a concrete candidate using ALL 5,327 provided
labeled images. No test images/labels enter fitting or normalization statistics.

Selection rule fixed before E021 scores: among a view recipe and/or V2 that add
at least 5 original-validation correct images and improve directionally over the
fresh-head seed 1337 baseline, choose the highest original-validation point estimate.
Break ties by fewer inference views, then original head. If neither shows a
confirmed directional gain, refit the original E013 recipe as a conservative
more-training-data candidate. Record actual selected source/confirmation evidence;
shared-validation selection is not an unbiased final-test estimate.

Keep the chosen encoder frozen. Train the head fresh from seed 42 on all supplied
training IDs, using the original-selected epoch count (E013 9, augmented 17, or the
predeclared E021 selected count). Same fixed head optimizer/settings. If augmented,
complete the two per-ID/epoch seeded view banks only for missing labeled IDs.
No final validation remains; DO NOT report fitting accuracy as validation or
copy a historical validation score onto the refitted model.

Retain original selected/confirmation checkpoints. Save the all-data model under
outputs/S003-refit-v1/best.pt, with checksum, exact source/cache/config/code/env,
all-data metadata and optional ten-view recipe. The original S002 ZIP and files
stay untouched so teammate GPU fine-tuning retains its pinned parent.

After fitting, automated test inference may prepare a candidate CSV preserving
all 1,340 sample IDs. This is a separate inference step, not the earlier E017–E022
validation experiments; no manual labeling, test fitting, answer recovery, public
leaderboard tuning, or Kaggle upload is authorized. Save the exact CSV/hash and
inference command. Final Kaggle selection/upload remains with the team.

Codex implements/executes under Jason's direction; retain AI disclosure and actual
contributions. Full trained assets remain private/ignored and need a team/instructor
accessible link for the final Gradescope package. No public score is promised.
