# E025-finetuned-features-v2

Pre-run retry under D-E025. Same checkpoint, original activations and recipe as v1. Match original first and last batch shapes using hashed producer config, keeping numerical tolerance unchanged. Validate all cached scene-head probabilities/labels before SVM fitting. Preserve failed v1. Codex implements and executes at Spencer's request.


Outcome: failed before prefix comparison because DataLoader returns ID tuples while metadata stores lists. The equality check compared container types. Fix converts IDs to list before comparing values; no tolerance or feature change. No model score. Preserve failure trace.

