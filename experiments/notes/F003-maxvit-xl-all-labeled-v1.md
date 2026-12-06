# F003 MaxViT XL final refit

After E061 passes fresh-image verification, refit the fixed E060 SVM using all
5,327 labeled rows and the same frozen features. Rebuild sigmoid calibration
folds on these labels. Codex runs this for Spencer. Final-fit validation has no
independent score because the former holdout is included in fitting.

Completed. The E060 classifier reproduced all fresh validation labels to a maximum probability difference of 2.22e-16. The rebuilt development vote reproduced all 979 correct labels. F003 trained on 5,327 rows, calibration converged without warnings, and serialized classifier reproduction was exact.
