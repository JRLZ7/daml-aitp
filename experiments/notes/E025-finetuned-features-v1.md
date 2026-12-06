# E025-finetuned-features-v1

Pre-run note, 2026-12-03. D-E025. Owner Codex at Spencer's explicit request.
Feature extraction only: E015 independent epoch-5 checkpoint, original activation
cache after frozen stem/stages 0-2, rerun tuned stage 3 and published pooling.
CPU four threads, batch eight. Verify metadata, prefix state, sampled full images,
IDs/targets and cached head parity on all validation examples. Record original
activation hashes and exact encoder checkpoint hash. No training, test data or
new accuracy claim. Output features.pt will feed E026. Never overwrite E015 cache.

Outcome: failed before feature extraction. Single-image prefix checks versus original batch-eight activations exceeded the 1e-5 absolute tolerance in 23/165888 elements (maximum absolute difference 2.90275e-5). No new model or accuracy. Retry v2 matches original first/last batch shapes rather than relaxing the tolerance. Failure trace and source snapshot preserved.

