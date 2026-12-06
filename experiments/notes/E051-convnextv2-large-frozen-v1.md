# E051 ConvNeXt V2 Large frozen encoder

2026-12-05. Codex executes as part of Spencer's 95% test accuracy goal.
First test the exact ImageNet-only ConvNeXt V2 Large checkpoint from D-E051.
Keep the committed split and the existing frozen head recipe. Use the published
288-pixel test transform, batch 4 and CPU4. Archive frozen features for a later
fitting-only diversity comparison if warranted. Report validation accuracy and
paired errors against E047 separately from the test target.

Completed with 961/1,066 (90.15%) on the shared validation split, up 14 images from the E015 frozen head. Frozen encoder hashes matched. Total runtime 51.13 wall minutes, including idle standby.
