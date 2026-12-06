# E060 MaxViT XL SVM

D-E059. Codex applies the E052 fixed C=1, standardization then L2 normalization
and sigmoid calibration recipe to E059. Use the established fitting folds and
committed validation IDs. Test data stays out of fitting and evaluation.

The fixed SVM scored 969/1,066 or 90.90%. On shared validation it corrected 6 of the 40 images missed by all six original members and by their vote. The images are in five categories, with two deli images. It beat the best original individual member in five categories, including 14/16 on children_room versus 11/16. These counts are descriptive. Full category totals are archived in category_audit.json.
