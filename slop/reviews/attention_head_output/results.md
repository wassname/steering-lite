# Attention-head output steering

Author: PI/OpenAI

- [x] Add `head_out` / `HeadOutC`: positive-minus-negative head output means, before attention output projections.
- [x] Support full attention and Qwen3.5 DeltaNet; optional manual `(layer, head)` selection.
- [x] Verify real extraction, exact projection-input edits, masked heads, generation, zero coefficient, detach and save/load.
- [x] Run `just check` and a two-rung `head_out` BS-bench smoke walk.

The reference is ITI (https://arxiv.org/abs/2306.03341) and sauersml/honesty-heads. This implementation uses the repository's last-real-token extraction, not the reference's answer-span averaging. Heads default to all selected layers' heads; no learned head ranking or attribution search. Normalization is once per layer after masking; `normalize=False` preserves raw means.

Mechanism: `delta[layer, head] = mean(pos) - mean(neg)`; zero unselected heads; optionally normalize the layer's concatenated direction; add `coeff * delta` before `o_proj` or `out_proj`. Output gating/norm is upstream of the edit. Q/K/V are not directly edited.

Failure to distinguish: adding at a block output could change logits and pass a basic smoke test while missing the requested site. The real-input test must inspect the actual projection input before/after the steering pre-hook, including heads that must remain unchanged. The hybrid test must exercise both full and recurrent attention.

## Verification

No behavioural-quality claim is made from random models.

- `targeted-final.log`: `13 passed, 67 deselected`, with `BEARTYPE=1`. This includes Llama, Qwen3 and hybrid Qwen3.5, exact prefill/decode projection-input additions, raw and normalized extraction checked against independent one-prompt forwards, zero coefficient, detach, multi-round addition, token masks, save/load and invalid head/layer rejection.
- `pipeline-final.log`: `80 passed in 23.68s` from `just smoke` after the final changes. Code and maintained tests are committed as `5cd658b`.
- `check-default.log`: default `just check` passed its 78 pipeline cases and ended with `SMOKE_PASS method=mean_diff rungs=2 bridge_doses=4`. The two later invalid-head cases are included in the final 80-case run above.
- `bsbench.log`: with `BEARTYPE=1`, `SMOKE_PASS method=head_out rungs=2 bridge_doses=4 certificate=/workspace/2026/lite/steering-lite/outputs/bsbench-smoke/wassname--qwen3-5lyr-tiny-random-gd32336fe/walks/head_out_s0_dev.json`. Both signs generated benchmark and legitimate-control answers. The tiny random model produced nonsense and unfinished answers, as expected; this verifies runtime integration, not behavioural quality.
- `baseline-beartype.log`: `12 failed, 56 passed` on unchanged commit `3d242756359bc5575275f30635a0ddaf3ce0ec08`, archived under `.local/head-out-baseline`. The failures are existing SSpace helper config annotations and stale nested extraction return annotations in spherical, directional_ablation, chars and angular_steering. They are outside this method; the final default check and head_out-only runtime-type check are recorded separately.
- `bfloat16-boundaries.log`: `PASS: bfloat16 model/state; list-of-tuples heads; zero and signed coefficients; detach restores exact logits`. This is a CPU Llama probe through the real train/attach/model path, not a production GPU test.
- `docs.log`: `just docs` regenerated README.md successfully.
- `independent_review.md`: Anthropic reviewer inspected installed Transformers source and confirmed the hook sites, head layout, sign, padding logic, stacking and save/load. Its test findings were fixed: choose valid Llama layers, use float zero with runtime typing, and accept JSON sequences before canonicalizing head pairs. Its extraction-identity gap is covered by independent unpadded model forwards in the current test. Manual heads must now cover exactly the selected layers; wrong layers/heads fail before extraction.

The first review was concurrent with repairs and refers to an earlier test revision. My steering message incorrectly said all initial failures were JSON-head typing; two were invalid Llama layer indices. Both failures and their fixes are preserved in the logs. All planned smoke checks have completed.

Unchecked: learned head selection, source-style answer-span extraction, behavioural quality, production-size GPU/FLA kernels. These are not claims of this change.
