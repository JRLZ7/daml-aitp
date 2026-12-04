# E022-architecture-screen-v1-swinv2

Predeclared under D-E022 / E022-architecture-screen-v1.
Owner: Codex. Requested: swinv2_base_window8_256.ms_in1k.
Actual checkpoint: swinv2_base_window8_256.ms_in1k. Authorized substitution: False.
Pinned source: 62a4492913c5c64d5b14c9b10c7fd947be4f5a43.
Same committed split/classes and fixed 30-epoch E013 head recipe; frozen encoder, published transforms.
CPU threads 4, extraction batch 8.
Profile estimate 3141.12s; hard deadline 2026-12-03T20:00:00-05:00.
No test fitting/inference. Save all results, source hashes and full validation reload.

## Outcome - 2026-12-03

Failed without an accuracy claim: Error(s) in loading state_dict for SwinTransformerV2:
	Unexpected key(s) in state_dict: "layers.0.blocks.1.attn_mask", "layers.1.blocks.1.attn_mask", "layers.2.blocks.1.attn_mask", "layers.2.blocks.3.attn_mask", "layers.2.blocks.5.attn_mask", "layers.2.blocks.7.attn_mask", "layers.2.blocks.9.attn_mask", "layers.2.blocks.11.attn_mask", "layers.2.blocks.13.attn_mask", "layers.2.blocks.15.attn_mask", "layers.2.blocks.17.attn_mask". 

