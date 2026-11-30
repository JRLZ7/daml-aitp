# E004 whole-image framing on Windows

Codex executes the comparison for Jason. Compare with E001-windows-20261121-152744 on the same 4,261 fitting and 1,066 validation IDs. Hypothesis and preprocessing are in D007 and configs/e004.yaml. Keep the exact ImageNet-1K V2 frozen encoder, input canvas, split, seed 42, CPU, head initialization, batch order, AdamW settings, 30 epochs and selection rule. Train a fresh head on each representation. Use overall accuracy and paired corrections/regressions. Report the fixed sample separately. Keep the baseline if the new policy loses; confirm any gain before promotion.

## Review before the run

Sorted baseline validation IDs, selected all five concert_hall to auditorium errors, then sampled five other errors and two correct controls independently with pandas sample(random_state=42). Compared the full photo and actual baseline resize/center crop for each. Sample IDs and outcomes are retained in the paired results.

- 000798, 002642, 002794, 003417, 004746 (concert halls): seating and screen remain in 000798; piano remains visible in 002642; stage chairs and balcony tiers remain in 002794. Side balconies are truncated in 003417. The orchestra remains visible in 004746 but the side walls are clipped.
- 005220 (salon), 001481 (bookstore), 000247 (airport), 003995 (bedroom), 000355 (living room): the counter, shelving, corridor, bed and sofa respectively remain visible. The airport crop emphasizes the exit sign and removes portions of the walkway sides.
- Correct controls 003968 and 003067 retain the counter/seating and lockers, respectively, despite losing peripheral layout. Cropping removes information in correct cases too.

These observations motivate a framing comparison. The design changes the visible area, object scale and border together.

## Outcome

The selected epoch was 16/30. E004 classified 818/1,066 images correctly (76.74%); E001 classified 829 (77.77%). E004 corrected 57 mistakes and introduced 68, for a net loss of 11. Both models were correct on 761 and both were wrong on 180. The descriptive paired bootstrap interval for the accuracy difference was -3.10 to +0.94 percentage points (2,000 resamples, seed 42).

In the fixed sample, E004 corrected the concert hall with the orchestra (train_004746), the bedroom and the living room. Four halls still went to auditorium, including the one with cropped side balconies. Both controls remained correct. Framing helped some images but the change in field of view, scale and padding cannot be disentangled here.

Verified all 318 encoder tensors, the shared split metadata, class order and training recipe against the Windows control. Reloaded validation inference reproduced all 1,066 E004 predictions. Retain the verified E001 center-crop checkpoint as the fallback. All comparison rows, sample outcomes and per-class counts are under experiments/metrics/E004-windows-whole-image/. Codex reviewed the local images, implemented the policy, trained and evaluated the model, and computed the comparisons at Jason's request.
