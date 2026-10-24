# Independent review: attention-head output steering (`head_out`)

Reviewer: reviewer-anthropic (read-only; no shell, no GPU). Scope: `src/steering_lite/variants/head_out.py`, contracts in `attach.py` / `extract_linear.py` / `vector.py` / `positions.py` / `config.py` / `target.py`, exports, `tests/test_pipeline.py` changes, `slop/reviews/attention_head_output/targeted.log` + `results.md`. Transformers source in `.venv` consulted for hook-site verification.

## Summary

The implementation hooks the right modules at the right point, with correct head layout, sign, padding handling, dtype/device casting, multi-round stacking, and `only_tokens` integration. I found **one test bug the parent's diagnosis missed** (2 of the 8 logged failures are *not* the beartype/heads issue), plus a few fail-fast gaps and validation gaps. No correctness bug found in the steering math or hook site.

**Correction to parent's guidance:** "All 8 initial failures were that issue" is not what the log shows. `targeted.log` has two distinct failure classes:
- 6× `BeartypeCallHintParamViolation ... heads=[[1, 0]] ... not tuple` (fixed by the annotation change — observed in current file line 37).
- 2× `ValueError: layer 2 out of range [0, 2)` in `test_head_out_projection_inputs[False-tiny_model]` and `[True-tiny_model]`, raised from `target.py:55` via `attach.train -> find_targets`. The tiny-random Llama has 2 layers; the test hard-codes `layers=(1, 2)`. **This will still fail after the rerun.**

## Observed (from source + log)

### Hook site — correct
- `head_out.py:48-56` `_projections`: `block.self_attn.o_proj` / `head_dim` for full attention, else `block.linear_attn.out_proj` / `head_v_dim`.
- Llama (`modeling_llama.py:287-288`): `attn_output = attn_output.reshape(*input_shape, -1)` → `self.o_proj(attn_output)`. Input to o_proj is `[b, s, h*d]` with heads outer. Matches `rearrange(delta, "h d -> (h d)")`.
- Qwen3.5 DeltaNet (`modeling_qwen3_5.py:553-558`): `core_attn_out = self.norm(core_attn_out, z)` (gated RMSNorm) → `reshape(batch, seq, -1)` → `self.out_proj(...)`. `head_v_dim` set at line 378, `out_proj = nn.Linear(self.value_dim, hidden)` at 418 where `value_dim = head_v_dim * num_v_heads`. The pre-hook therefore edits post-gate/norm, pre-projection, as the docstring claims.
- Qwen3.5 decoder layer (`modeling_qwen3_5.py:761-764`) has exactly one of `linear_attn` / `self_attn`, so the `hasattr(block, "self_attn")` dispatch is sound for that family.
- `register_forward_pre_hook` returning `(select(shifted, x), *args[1:])` is the correct way to replace a Linear's input.

### Dimensions / dtype / device — correct
- Extraction `head_out.py:76-78`: `rearrange(... "(h d) -> h d", d=head_dim)` on `[h*d]` → `[h, d]`. Range check `0 <= head < in_features // head_dim` at line 70 is the right head count for GQA (o_proj in = `num_attention_heads * head_dim`) and DeltaNet (`num_v_heads * head_v_dim`).
- Runtime `head_out.py:95-96`: `.to(x)` casts to input dtype+device; `cfg.coeff *` scalar. Buffers cast to `cfg.dtype` by `_install_state` (`attach.py:79-88`).
- Stacking: `delta.unsqueeze(0)` → `[1,h,d]`; `Vector.__add__` cats dim 0; `install` sums over k (`stacked[layer]["delta"].sum(0)`). `Vector * alpha` scales linearly. Consistent with `vector.py` contract.

### Extraction sign and padding — correct
- `pos.mean(0) - neg.mean(0)` (line 76): positive-minus-negative as specified.
- `record_linear_inputs` (`extract_linear.py:90-93`): `last_idx = mask.shape[1] - 1 - mask.flip([-1]).argmax(-1)` — picks last real token for both left and right padding; forward hook captures `args[0]` of the Linear = exactly the tensor the runtime pre-hook will edit. Same tensor site for extract and apply.

### Save/load config
- `heads` now annotated `tuple[tuple[int, int], ...] | list[list[int]] | None` (line 37); `__post_init__` canonicalizes to tuple-of-tuples (line 44). `from_dict` passes JSON lists → accepted. `dataclasses.replace` in `Vector.__call__` re-invokes `__init__` with already-canonical tuples → accepted. `to_dict`/`asdict` → JSON lists → round-trips. Test asserts `loaded.cfg.heads == cfg.heads`.

### Cached generation / positions
- `select(shifted, x)` with default `seq_dim=1` on `[b, s, h*d]`; decode step `s=1` under `only_tokens` returns original per `positions.py:43-44`. Without a mask, every position (prefill and decode) is steered, as specified. `test_attention_hybrid_generate[head_out]` and `test_user_positions_mask[head_out]` passed in the log (3 passed: those two + `test_methods_list_covers_registry`).

### Could tests pass with wrong-site edits?
`test_head_out_projection_inputs` registers `raw` pre-hooks **before** attach and `edited` pre-hooks **after** attach on the exact `o_proj`/`out_proj` modules, then asserts `edited == raw + coeff * delta.flatten()` in both prefill and a cached decode step, plus `count_nonzero(delta[others]) == 0`. A block-output or residual edit would give `edited == raw` and fail. So the site is discriminated. What it does **not** discriminate: whether `delta` is actually `mean(pos) - mean(neg)` of those projection inputs (see gaps).

## Findings

### F1 (test bug, will still fail) — `tests/test_pipeline.py` `test_head_out_projection_inputs`, `tiny_model` parametrization
Evidence: `targeted.log`: `ValueError: layer 2 out of range [0, 2)` for both `[False-tiny_model]` and `[True-tiny_model]`; `LlamaForCausalLM(... (layers): Mo...` with 2 layers. Test line: `cfg = sl.HeadOutC(layers=(1, 2), heads=((1, 0), (2, 1)), ...)`.
Minimal fix: choose layers/heads per fixture, e.g. `layers, heads = ((0, 1), ((0, 0), (1, 1))) if model_fixture == "tiny_model" else ((1, 2), ((1, 0), (2, 1)))`. Keep `(1, 2)` for `tiny_hybrid` because `layer_types = [linear, linear, full, linear]` makes layers 1 (DeltaNet) + 2 (full attention) the only pairing that exercises both sites. The loop `for layer in cfg.layers` and `selected = [head for li, head in cfg.heads if li == layer]` already generalize.
Check that would disprove: rerun shows these two tests pass — it cannot, given `find_targets` validation at `target.py:52-55`.

### F2 (fail-fast gap) — `head_out.py:79-82` silent all-zero layer
If `cfg.heads` is given but some layer in `cfg.layers` has no `(layer, head)` entry, `mask` is all-False, `delta` becomes all zeros, and with `normalize=True` `0 / (0 + 1e-8) = 0`. That layer silently steers nothing. Conversely a `heads` entry for a layer not in `cfg.layers` raises a bare `KeyError` at line 69 (`projections[layer]`) — fails, but uninformatively.
Minimal fix: in `__post_init__` or `extract`, `raise ValueError` if `cfg.heads` is not None and `{li for li, _ in heads} != set(layers)` (or at least `⊄`). Alternatively derive `layers` from `heads` when `heads` is set. House rule: "Fail fast... no fallbacks."
Affected inputs: any user cfg with `heads` and `layers` disagreeing. Not exercised by current tests.

### F3 (fail-fast nit) — `head_out.py:84` `+ 1e-8` guard
Masks a zero-norm delta (e.g. identical pos/neg means, or F2). Under "no defensive programming," consider asserting `delta.norm() > 0` instead. `query_steer.py` uses the same `ε` pattern, so this is a repo-consistency choice rather than a bug.

### F4 (robustness nit) — `head_out.py:52-56` unsupported architectures
A block without `self_attn` or `linear_attn` raises `AttributeError: ... has no attribute 'linear_attn'` — does fail, but misleading for e.g. Mamba-only or MoE-attention blocks lacking `head_dim`. Optional: explicit `RuntimeError(f"layer {layer}: no self_attn.o_proj or linear_attn.out_proj")`.

### F5 (type-hint nit) — `head_out.py:37`
`tuple[tuple[int, int], ...] | list[list[int]] | None` rejects mixed forms (`[(1, 0)]`, `((1, 0),)` is fine, `[[1, 0]]` fine). Under `BEARTYPE=1` a user passing a list of tuples will get a beartype error. `Sequence[Sequence[int]] | None` (from `collections.abc`) with the existing canonicalization is simpler and covers all. Not a blocker.

## Validation gaps (recommended checks)

1. **Rerun targeted tests under `BEARTYPE=1`** after fixing F1; current log predates the heads fix and F1 is unfixed.
2. **Extraction identity check** (closes the self-referential gap): with `normalize=False`, independently hook `o_proj`/`out_proj` input, run POS and NEG, take last-real-token rows, and assert `vector.stacked[layer]["delta"][0] == rearrange(mean_pos - mean_neg)` on selected heads. Also add `head_out` to `test_cache_extract_batch_invariant_and_label_swap` style coverage (batch_size 1 vs 2 equality; `train(NEG, POS)` gives exact negation). The existing test parametrization keys on `"c"`; generalize to the method's stacked key.
3. **Padding side**: run extraction on `tiny_model` with `tok.padding_side` forced to `"left"` and `"right"` and assert identical `delta` (the index formula should make them equal up to numerical noise; DeltaNet left-padding depends on `apply_mask_to_padding_states`).
4. **F2 guard test**: `HeadOutC(layers=(1,), heads=((2, 0),))` should raise a clear error; `HeadOutC(layers=(1, 2), heads=((1, 0),))` should raise rather than produce a zero layer.
5. **`just check`** and the two-rung BS-bench smoke walk listed in `results.md` are still unchecked boxes; no evidence supplied.
6. **`sl.save` attached path** (block-buffer save via `_state_to_safetensors_dict`) is exercised for `value_gram` but not `head_out`; cheap to add or confirm equivalent.

## Non-findings (checked, OK)
- Exports: `HeadOutC` in `__init__.py` imports and `__all__`; `head_out` in `variants/__init__.py`; `METHODS` and `MULTI_OK` include it; `_make_cfg` entry present.
- `cache_intervention = True` path in `attach.py:129-148`: state lands on blocks, no block hook installed, `install()` receives `{li: stacked}` with int keys — matches `_projections(model, stacked)` usage.
- Multi-round: `_train_two(multi=True)` → `replace(cfg, r=-1)` skipped (no `r`); `+` cats to `[2,h,d]`; `sum(0)` at install.
- `normalize=True` norm is Frobenius over the masked `[h, d]` → relative head magnitudes preserved per docstring.
- Qwen3.5 full-attention output gate (`sigmoid(gate)`) is upstream of `o_proj`, so the edit is post-gate; docstring is accurate.

## Residual risks
- No behavioural/quality evidence (random models only), per task constraints.
- DeltaNet CPU fallback kernels vs. FLA kernels on GPU could differ in how padded rows are handled during extraction; not verified here.
- bf16 runtime: `delta` extracted in fp32 then cast to `cfg.dtype`; unit-norm deltas in bf16 lose ~3 significant digits — same as other methods, acceptable.