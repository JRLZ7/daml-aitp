# E057 keep ViT Base and add both Large SVMs

After the S008 tie and E056 replacement result, Codex tests one fixed seven-way
equal vote. Compare against the six-way E053 vote, with the two SVMs refitted
and independently calibrated inside each original E047 fitting fold. Advance
only with positive aggregate fitting gain, wins in two or more fitting folds
and at least 978 correct shared validation predictions. This is an exploratory
model decision after previous holdout results. No test data is involved.

Completed. The seven-way vote scored 975/1,066 (91.46%) versus the six-way vote's 973. It corrected six and regressed four. Fitting-fold gains were +3, 0 and +3. The reused validation comparison gained two examples and missed the predeclared 978 threshold. No final refit or submission.
