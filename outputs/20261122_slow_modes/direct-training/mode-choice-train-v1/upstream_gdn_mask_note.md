File: `src/transformers/models/qwen3_5/modeling_qwen3_5.py`.
Function: `apply_mask_to_padding_states`, called by `Qwen3_5GatedDeltaNet.forward`.
Reproduced in Transformers **5.12.1**, Qwen3.5-9B BF16, with identical left-padded tokens and masks.
The guard `attention_mask.shape[0] > 1` skips a valid prefill padding mask for a batch of one.
Removing only that guard in a diagnostic probe reduced the bare singleton-vs-batched block-0 max absolute difference from **4.3125 to 0.03125**.
