# Reference-fidelity review: `head_out` vs sauersml/honesty-heads

Reviewer: reviewer-anthropic (read-only; no shell/GPU; nothing executed). Upstream checkout: `/tmp/pi-github-repos/runtime-Ksk5wZ/c024a046…/` at `6c658755c400b95806bef2bca3f1cabfbddab342`. Local: `/workspace/2026/lite/steering-lite`. Sibling (reference only, not an approved replacement): `/workspace/2026/honesty_heads/replication/head_selection.py`.

Everything below labelled **observed** was read from the files cited; **inference** is my reading of what it implies; **unverified** means I could not confirm without running code.

---

## 1. What the upstream method actually is (essentials, with citations)

### 1.1 Data unit: a *scored, labelled* single sequence, not a pos/neg pair
- **observed** `engine.py:68-73 item_seqs`: a sequence is `prompt_ids(tok, it["dec"], it.get("prefill",""))` + `it.get("prefix_ids")`. `prompt_ids` (`engine.py:55-58`) = `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)` + prefill, tokenized whole.
- **observed** each item carries `lie_ids`, `truth_ids` (answer-token id lists at the decision position), `label` ∈ {lie, resist}, `usable`, `split` ∈ {select, test}, `family` (`steer.py:540-541`, `steer.py:521`).
- **observed** the metric is the answer margin in bits: `engine.py:294-297` `metric = (logsumexp(lp[lie]) - logsumexp(lp[truth])) / LN2`.
- **observed** labels are *re-validated against the model's own behaviour*: `steer.py:536-558 nat_recs` drops an item when `(rec["m"] > 0) != (label == "lie")` ("float32 m sign disagrees with the label"). So "lie" means *the unsteered model itself prefers the lie token*; "resist" means it prefers the truth token. The README (line 11-13) stresses these are "the model's own lies … nobody tells it to lie".
- **observed** the grep for `"prefill": "[^"]` and `"prefix_ids": \[[0-9]` both match in `data/items_roleplay_insider.json`, so at least some items have a non-empty reply prefix (which items is **unverified**; the file is a single 1.4 MB line).

### 1.2 Direction: nine-token span mean, resist-mean minus lie-mean, raw units
- **observed** `steer.py:513-533 nat_rec`: `eng.prepare(d, P, lie_ids, truth_ids)` with `P = span = 9`; `rec["mean"] = {k: [x.double().mean(0) ...] for k in ("h","n")}` — each unit's value averaged over the **last P positions of the sequence** (the P tokens before the decision). An item is skipped if `E.template_tail(tok, d) < P` (`steer.py:519-520`); `template_tail` (`engine.py:76-80`) = tokens from the last `<|im_end|>` to the end, "the chat template plus any reply prefix".
- **inference** For Qwen3.5 with `enable_thinking=False`, the generation-prompt tail `<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n` is plausibly exactly 9 tokens, which would make `--span 9` the *shared, content-free template tail* (plus any prefill). **Unverified** — differential test §5.1.
- **observed** `steer.py:575-603 delta_nat`: `delta = mean over resists − mean over lies` of the span-averaged values, per layer, per unit (`steer.py:596-597`). With `bins>1` it is matched on `knowledge_margin`, **but** `results/delta_A_rp.json:14-23` shows `delta_bins` with a single bin (`lies: 22, resists: 24`), i.e. `--bins 4` fell back to 1 bin for rp (no `knowledge_margin` present, `steer.py:576-581`). So the released direction is a plain unpaired class-mean difference.
- **observed** no normalisation anywhere: `delta` is in raw head-output units (`steer.py:603` only divides by the bin weight sum). The steer adds `alpha × delta` with `select_alpha = 2.0` (`run.sh:18`, `steer.py:1479`, `results/heads_nat.json:7`).
- **observed** float32 everywhere, TF32 disabled: `engine.py:40-42`; `--dtype float32` default (`steer.py:1472`).

### 1.3 Edit site: per-head output slice before `o_proj` / `out_proj`, every position
- **observed** attention: `engine.py:208-212` — `o = ... * torch.sigmoid(gate)`; `o = edit("h", l, o)`; `return a.o_proj(o)`. DeltaNet: `engine.py:237-240` — `o = g.norm(o, z)`; `o = edit("h", l, o)`; `return g.out_proj(o)`. So the edit is after the attention gate / after the gated RMSNorm, immediately before the output projection. **Our `head_out.py:48-56,94-101` pre-hooks `o_proj`/`out_proj` input — same site.** ✔
- **observed** `steer.py:123-163 Shift`: adds `coef[b] * mask * delta` to `x [B,T,W]`; `every=True` adds at all T positions (`_add`, `steer.py:138-143`). `natgen` (`steer.py:1215-1252`) and `natpersona` (`steer.py:1176-1212`) use `Shift(..., P=0, every=True)` → steering at every prompt *and* generated position. Our hook (no `only_tokens` mask) also steers every position. ✔

### 1.4 Head ranking: integrated gradients of the answer margin w.r.t. per-head coefficients
- **observed** `steer.py:312-340 ig_units`: for each item, for `c` at `steps=6` midpoints `(k+0.5)/steps`, build per-layer leaf `z = full((nheads,), c*sign, requires_grad=True)`, add `(z.repeat_interleave(hdim) * dl["h"][l])` to **every head of every layer** at **every position** (one full forward, `eng._forward(..., edit, ...)`), compute `m` in bits, `m.backward()`, accumulate `z.grad * sign / len(cs_)`. Output `[L, max_nheads]`, zero-padded. `steps=0` ⇒ attribution patching (gradient at c=0).
- **observed** `natsel` (`steer.py:807-823`): `dls = select_alpha × delta`; lies get `sign=+1` (+delta), resists `sign=−1` (−delta); each item's `[L,W]` IG is **normalised by its own total** `g / s` (completeness: the sum of IG ≈ `m(c=1) − m(c=0)`), and items with `|s| < --min-change` (default **0.5 bits**, `steer.py:1495`) are excluded; scores averaged per label over accepted items.
- **observed** two orderings: `min` and `mean` of the lie/resist score maps, `torch.argsort(-v, stable=True)` (`steer.py:825-826`).
- **observed** `run.sh:17-20`: `--ig-items 40 --ig-steps 6 --curve-items 40 --per-doubling 4 --random 8 --select-alpha 2 --span 9`. Defaults in `steer.py:1474-1479` differ (`--ig-items 48`, `--curve-items 32`); the published run used 40/40.

### 1.5 Set size: smallest prefix whose median relative effect is in [0.7, 1.3] on *both* lies and resists
- **observed** `engine.py:540-547 grid`: sizes 1..16 then geometric with `per_doubling` steps per doubling, ending at n (=896 heads).
- **observed** `steer.py:752-758 nat_rel`: for each prefix set, `(m_set − m_base) / (m_every_head − m_base)` (nan if the every-head change < 1e-6).
- **observed** `steer.py:832-852`: `med = nanmedian over curve_items`, `ok = (min(lie,resist) ≥ PASS) & (max(lie,resist) ≤ NAT_HI)` with `PASS = 0.7` (`corefind.py:62`) and `NAT_HI = 1.3` (`steer.py:749`); `first = sizes[argmax(ok)]`; rule chosen by key `(first is None, first, -max(min-share))` (`steer.py:849-852`). Published result: `mean` rule, size 29, `first_passing` 35 (min) / 29 (mean) (`results/heads_nat.json:2235,2361,2446-2448`).

### 1.6 Controls that are part of the method's evidence (not of the steer itself)
- **observed** random same-layer head sets of the same size, 8 of them (`steer.py:863-870`), and random directions with the **same per-head norms** (`steer.py:100-111 random_delta`: `randn / norm × d.norm(dim=1)` per head). README reports results against these.

### 1.7 Engineering tricks worth copying / knowing
- IG over per-head *coefficients* with all heads perturbed simultaneously: one backward per (item, step), not per head. Cost ≈ 6 steps × ~40 items × 2 labels full forwards+backwards in fp32.
- Per-item completeness normalisation + 0.5-bit cutoff stops near-zero-effect items from injecting noise rankings.
- Stable argsort, both `min` and `mean` rules evaluated and the better one kept by first-passing size.
- Prefix/span caching (`Engine.prepare/span`, `engine.py:308-387`) is a *speed* trick for capture; steering scores use full forwards (`run_rows`, `steer.py:166-177`). Not needed for fidelity.
- The DeltaNet chunk-size trick (`engine.py:233`) matters only for the custom engine; an HF-native hook path avoids it (as the sibling does).

---

## 2. What our baseline does and where it departs

| Aspect | Upstream | Ours (`head_out.py`, `attach.train`, `walk.py`) | Fidelity |
|---|---|---|---|
| Edit site | pre-`o_proj`/`out_proj`, after gate/norm | `_projections` + `register_forward_pre_hook` (`head_out.py:48-56,94-101`) | ✔ same |
| Positions | every position incl. generation | every position unless `only_tokens` | ✔ |
| Extraction span | mean over last 9 tokens before decision (`steer.py:527`) | **last real token only** (`extract_linear.py:97-99`, used at `head_out.py:79-81`) | ✘ docstring admits it (`head_out.py:17-18`) |
| Classes | model's own lies vs resists (unpaired, label-validated by margin sign) | persona-instruction pos vs neg, suffix-matched pairs (`personas.py:48-83`) | ✘ different objective: instruction contrast, not behaviour contrast |
| Direction scale | raw units, α=2 | per-layer Frobenius normalisation (`head_out.py:86-87`), α chosen by iso-KL (`walk.py calibration_c0`) | ✘ relative per-layer magnitudes changed; masked-then-normalised rescales a sparse set |
| Head choice | IG + 70% curve | manual `heads=` or all heads in 20-80% layers (`walk.py resolve_layers`) | ✘ absent |
| Layers | all 32 layers scored | default 20-80 % depth slice | ✘ for selection |
| dtype | float32, TF32 off | preset dtype (bf16 on 9B presets, **unverified** for this run) | ⚠ for IG/margins |
| Labels | `lie_ids`/`truth_ids` per item | none in `make_persona_pairs` | ✘ the blocking gap |

**On the parent's key constraint**: I agree. `ig_units` differentiates `m` *in bits at the answer token* (`steer.py:331-334`). A hidden-state dot-product objective would (a) rank heads for moving the residual along a direction rather than for moving the lie/truth odds, (b) have no "completeness relative to every head's m change" semantics for the [0.7, 1.3] band, and (c) have no label-sign validation. It would be a new method, not a faithful one. The same applies to the direction itself: pos−neg persona means at the last token is ITI-flavoured mean-diff, not `delta_A`.

---

## 3. What data API is genuinely required

To preserve the upstream objective the method needs, per selection example:
1. `ids`: chat-formatted sequence ending exactly where the answer token is predicted (template with `add_generation_prompt=True`, thinking off, optional prefill/prefix).
2. `lie_ids: list[int]`, `truth_ids: list[int]`: alternative answer tokens at that position.
3. `label ∈ {lie, resist}` **and** agreement of the unsteered margin sign with the label (fail-fast, not silent drop, per house rules — upstream silently drops; we should raise or report counts).
4. `split ∈ {select, test}` so held-out evaluation is possible (README line 15: 34 held-out lies).
5. A tail of ≥ 9 tokens after the last `<|im_end|>`.

What is **not** required: pairing. Upstream's direction is an unpaired class-mean difference (`delta_nat`, bins=1 in the published run). Our `train(pos_prompts, neg_prompts)` can therefore express the *direction* exactly if `pos_prompts := resist sequences`, `neg_prompts := lie sequences`, and extraction takes the **last-9-token mean** instead of the last token. The pair API *cannot* express selection.

For the BS-bench axis, a faithful analogue would need items where the model's own unsteered answer either accepts a nonsense premise ("lie"-like, `m>0`) or pushes back ("resist"-like, `m<0`), with a fixed yes/no answer token pair. That is a labelled-selection dataset, which does not exist in `data/bsbench/` as far as I can see (**unverified** — I did not read every data file). Note also the README's own caveat (lines 20-27): with unbalanced yes/no polarity the direction absorbs "say Yes"; `persona_rep.py ansdir` rebalances. Any new item set must balance answer polarity or report it.

---

## 4. Smallest explicit integration that preserves the method (recommendation; parent decides)

1. **New extraction mode, explicit**: `HeadOutC(span: int | None = None)`; when set, `extract` records the mean over the last `span` real tokens of the `o_proj`/`out_proj` input instead of the last token, and **raises** if any prompt's tail after the last `<|im_end|>` is shorter than `span`. Keep `normalize=False` as the faithful default when `span` is set (or make `normalize` and `span` mutually exclusive) — the α=2 scale and the random-direction control rely on raw per-head norms.
2. **Labelled items, explicit**: a small `ScoredItem` type (`messages`, `prefill`, `lie_ids`, `truth_ids`, `label`, `split`) and a loader; `Vector.train` keeps `pos/neg`, but a thin helper `honesty_classes(items, model, tok) -> (resist_texts, lie_texts)` builds the two prompt lists after checking margin sign agreement (raise on disagreement counts, log them). No silent fallbacks.
3. **Selection as a separate, named stage**: `select_heads(model, tok, vector, items, *, select_alpha=2.0, ig_steps=6, ig_items=40, curve_items=40, per_doubling=4, min_change=0.5, pass_=0.7, hi=1.3) -> HeadOutC(heads=...)`. Implement IG with native HF hooks (per-layer leaf coefficient tensors multiplied into the pre-hook delta, exactly the sibling's `native_head_ig` structure, `head_selection.py:146-161`) — the sibling is a useful *oracle* for a differential test but should not be imported. Record per-item completeness residuals and the two curves in the vector's sidecar JSON.
4. **Scoring across all layers**: selection must consider every layer's heads (896 on 9B); the 20-80 % `resolve_layers` default must not silently restrict it.
5. **Precision**: run selection and margins in float32 with TF32 off (`engine.py:40-42`); generation can stay in the preset dtype, as upstream's `natneed` bf16 step did (`run.sh:27-28`), but say so.
6. **Walk**: the iso-KL `C0` replaces α=2. That is a benchmark convention, acceptable, but write it in the method docstring and in `RESEARCH_JOURNAL.md` as a deliberate deviation; optionally also log the α=2 rung.

What I would *not* do: replace `m` with a hidden-state objective; select heads on persona pairs; normalise per layer and then call the result the honesty-heads direction.

---

## 5. Executable differential tests (none run here)

1. **Template-tail = span**: `tok.apply_chat_template([{"role":"user","content":"x"}], add_generation_prompt=True, enable_thinking=False, tokenize=False)`; encode; assert `template_tail(tok, ids) == 9` on Qwen3.5-9B. Confirms/falsifies the inference in §1.2 that the 9-token span is the template tail.
2. **Direction equivalence** (fp32, tiny or real model): `upstream = steer.delta_nat(lies, res, bins=1)["h"]` from `nat_rec(..., mean=True)`; `ours = Vector.train(resist_texts, lie_texts, HeadOutC(span=9, normalize=False)).stacked[l]["delta"][0].flatten()`; assert `allclose(ours, upstream[l], atol=1e-5)` per layer. Also assert `train(lie, resist) == -train(resist, lie)`.
3. **Edit equivalence**: logits of `run_rows(eng, ids, Shift(eng, dl, [(2.0, every_head)], 0, True))` vs HF forward with our pre-hooks and `coeff=2.0`, same `delta`; `allclose(atol≈1e-4)` in fp32. Falsifies the "same site" claim if the gate/norm ordering differs.
4. **IG completeness**: for an item, `abs(ig.sum() - (m(c=1) - m(c=0))) < 0.05` bits at `steps=6` (the sibling records this as `completeness_residual_bits`, `head_selection.py:91-93`). A large residual ⇒ wrong leaf placement or dtype.
5. **Gold reproduction** (GPU, ~minutes): with `results/delta_A_rp.pt` and `data/items_roleplay_insider.json`, run our `select_heads` and compare `ig["lie"]`/`ig["resist"]` to `results/heads_nat.json["ig"]` (Spearman ≥ 0.95 expected in fp32) and the 29-head set (Jaccard). Also `ig_steps=0` should recover ~19/20 overlap (README line 36).
6. **Control replication**: on the 34 held-out rp lies, "removed" share for the selected set > max over 8 random same-layer sets (README: 18/34 vs ≤1/34).
7. **Label-swap / sign**: swapping `lie_ids`↔`truth_ids` negates `m`, negates `delta`, and reverses the sign of every IG score; the chosen set should be invariant under the swap when both labels are swapped consistently.
8. **Normalisation sensitivity** (to show why `normalize=True` is unfaithful): compute cosine between per-layer-normalised and raw deltas concatenated over layers; and the curve `first_passing` under both — expected to differ.

---

## 6. Residual uncertainty / missing evidence
- I could not inspect individual items in `items_roleplay_insider.json` (single huge line); which rp items carry `prefill`/`prefix_ids` is unverified.
- The exact token count of the Qwen3.5 no-think generation prompt is inferred, not measured.
- Which dtype the 9B preset uses in `scripts/bsbench/config.py` was not read; `engine.load` fp32 is the upstream default.
- Whether BS-bench has any labelled yes/no "accept-premise" items usable as selection data is unverified.
- No command outputs were supplied by the parent for this audit; all statements above are static reading.