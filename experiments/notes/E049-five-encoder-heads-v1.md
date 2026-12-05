# E049 five-encoder classifier comparison

2026-12-05. Spencer requested the comparison, and Codex implements and runs it.
D-E049 compares one hidden layer with a matched linear head and E047 equal voting.
Use the original split and five pinned frozen feature caches. Select epochs on
inner fitting subsets, score untouched fitting folds, and use the median selected
epoch for the full development fit. Evaluate the committed validation split once.
The MLP advances only if it wins at least two fitting folds, wins aggregate fitting
accuracy, and beats both validation baselines by at least five correct images.

Completed in 23 seconds. Shared validation scores were 952/1,066 (89.31%) for the MLP, 955/1,066 (89.59%) for the matched linear head and 968/1,066 (90.81%) for E047. The MLP scored 3,824/4,261 across fitting folds versus 3,817 for the linear head, with one win, one tie and one loss. Both saved heads reproduced their validation probabilities exactly. The promotion gate failed. S007 remains the best reported submission at 91.293% test accuracy. Codex ran ten related tests successfully and verified the finished comparison.
