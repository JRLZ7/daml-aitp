# S010 MaxViT XL uncertainty-weighted submission

D-E062. Export the fixed E062 rule using the seven already cached member
arrays from S009. Check the source archive and original CSV against their
hashes, reproduce the S009 labels, and validate the new CSV against the
official sample order and class list. Spencer requested the weighting
experiment and Codex generates and verifies this local candidate.

Completed locally. The rule increased MaxViT XL's weight on 75 of 1,340
rows and changed eight labels relative to S009. An independent calculation
matched all 1,340 labels in official sample order and verified the original
S009 checksum. Official S010 accuracy is unknown.
[Export verification](../metrics/S010-maxvit-xl-uncertainty-v1/verification.json)

Spencer reported 91.71% test accuracy on December 5, 2026, up 0.168
percentage points from S009. [Reported score](../metrics/S010-maxvit-xl-uncertainty-v1/reported_test_result.json)
