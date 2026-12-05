# E056 ViT Large replacement vote

D-E054. Replace E047's ViT Base member with E055 and keep the five-way equal vote.
Compare against the original vote in matching fitting folds with local SVM
calibration. Compare fixed validation predictions against E047 and E053. Require
positive fitting net, two fitting-fold wins and at least 978 correct validation
images before considering a separate final refit. The shared validation set has
been reused extensively. Codex executes for Spencer.

Completed with 968/1,066 (90.81%), tied with E047 and five below E053. Corrected ten and regressed ten, with 23 differing labels. Fitting net +23, all three folds improved, but the validation gate was missed.
