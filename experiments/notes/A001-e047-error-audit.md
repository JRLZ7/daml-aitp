# A001 E047 recurring error audit

Spencer requested this diagnostic and Codex ran the comparison and reviewed the
labeled images. The fitting analysis uses the five E047 out-of-fold probability
files. The validation analysis reproduces the verified E047 equal vote on the
committed split. Fitting folds reuse the selected frozen encoders and recipes.
Validation counts are descriptive because the split has been reused.

| Split | Equal-vote errors | Any member correct | All members wrong | True class in vote's top two |
| --- | ---: | ---: | ---: | ---: |
| Fitting out of fold | 431 | 232 | 199 | 305 |
| Shared validation | 98 | 51 | 47 | 63 |

The most actionable recurring pairs were auditorium / concert hall (16 fitting,
6 validation) and bookstore / library (13 fitting, 7 validation). Auditorium /
movie theater had 13 fitting and 2 validation errors. A top-two pair vote override
could select an existing member only when that member chose the other class.
Among the 238 pair/member rules with any fitting correction, the best observed
net was +4 fitting examples. Bookstore / library with EfficientNetV2-M corrected
4 and broke 1, for net changes of 0, +1 and +2 by fold. These rules were screened
on the same fitting predictions that produced the scores, so even those small
gains are optimistic and provide weak evidence for deployment.

The private image review covered 12 fitting errors, with six also viewed under
all five published preprocessing policies. An auditorium with a stage and rows
of seats, a movie theater with a projection screen, bookshelves alone, and a
deli produce counter showed overlapping visual cues. Some transforms change the
framing, but the six comparisons did not expose a repeated case where a decisive
cue visible in the original disappeared across the model inputs. This small
sample cannot rule out cropping errors elsewhere or establish incorrect labels.

A reasonable follow-up is one regularized bookstore/library specialist on the
existing frozen features. Fit and check it inside the fitting folds, route only
when those two classes are the ensemble's top predictions, and count the effect
on all routed rows including other true classes. Treat this as a small pilot.
The two recurring pairs account for only 13 validation errors, even before
regressions, so the audit does not support a promise of a comparable test gain.
No specialist was fitted. The row counts, hashes and exploratory fitting rules
are in [the audit report](../metrics/A001-e047-error-audit/audit.json). The private
image sheets are kept under ignored local outputs.
