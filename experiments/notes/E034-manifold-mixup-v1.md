# E034-manifold-mixup-v1

Pre-run, 2026-12-04. D-E033. Codex at Spencer's request to improve current models
toward >=92%, keeping unrun backbones paused. Run sequentially after E032 to fit
memory. Start from independently reproduced frozen ConvNeXt control947/1066,
outputs/E015-convnext-independent-v1-control/best.pt (SHA256
464f140c02a9294f10d54492b53b0ee13157d605a020b942293a00e4c38f7b61).
Reuse E031's five fitting prefix views only after explicit equivalent-prefix
checks. Mix fitting activations with lambda~Beta(.4,.4) and a random within-batch
permutation; optimize the weighted two-label cross-entropy, no label smoothing.
CPU4, batch16,20max epochs, stage/head LR1e-5/1e-4, AdamW decay.05, cosine.1,
trainable-only EMA.999. Preserve epoch0, select highest raw/EMA center accuracy,
ties earliest epoch then raw. Stop early only at981/1066. Fixed two-view TTA and
50/50 combination with E028 follow selection; full-image parity required.
Training mixed-target accuracy is a weighted diagnostic, not image accuracy.
No main-validation or test rows enter fitting/mixing. No gain claimed before
execution; main validation has guided previous choices. This combined recipe
does not isolate the mixup effect. Preserve stronger previous artifacts.

2026-12-04 interrupted by Windows restart at04:52:51. No final verification completed. Artifacts preserved; D-E040 reserves new recovery IDs.
