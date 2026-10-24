# Reference-fidelity review (follow-up): replaced `head_out` vs sauersml/honesty-heads @ 6c658755

Reviewer: reviewer-anthropic, read-only (no shell/GPU; nothing executed). Files read: `src/steering_lite/variants/head_out.py` (full), `attach.py:196-262`, `vector.py`, `config.py:44-62`, `scripts/bsbench/walk.py:99-135,160-280,610`, `scripts/bsbench/results.py:668-680`, `tests/test_pipeline.py:44-146,420-650`, `docs/vendor/honesty-heads/{PROVENANCE.md,code/*}` (spot-checked `steer.py:312,575,749,752,1496`, `corefind.py:62`), `.venv/.../transformers/models/qwen3_5/modeling_qwen3_5.py:420-540`, logs `source-typed-final.log` (11 passed), `source-pipeline-final.log` (78 passed), `source-differential.log` (10 passed), `source-bsbench.log` (smoke extraction + `SELECTED 4/4`, log ends mid-calibration — the parent says the new smoke is still running; no SMOKE_PASS line is in the file I read).

Observed = read in the files; inference = my reading; unverified = would need a run.

---

## 1. Source-fidelity verdict: the algorithm is now faithfully reproduced

Line-by-line correspondence (observed):

| Source step | Upstream | Ours | Match |
|---|---|---|---|
| Sequence | `engine.py:55-73` template(thinking off)+prefill, tokenised whole, `+ prefix_ids` | `head_out.py:88-89` | ✔ (tested `test_head_out_source_loader` vs `item_seqs`/`template_tail`) |
| Candidate order / seed | `corefind.py:105-107 seeded`, key `f"{fam}/select/{label}"` | `head_out.py:154-155` `default_rng(crc32(...)).permutation` over file-ordered candidates | ✔ |
| Tail ≥ P, margin-sign check, caps | `steer.py:519-520,536-558` | `head_out.py:166-191` (cap `max(n_select, ig_items)`; same drop rule; logged) | ✔ |
| Margin | `engine.py:294-297` | `head_out.py:140-142` | ✔ (tested vs `eng.prepare().m`, atol 1e-5) |
| 9-token span mean of pre-`o_proj`/`out_proj` input, double | `steer.py:527`, `engine.py:208-212,237-240` | `head_out.py:175-178` pre-hook `args[0][0,-span:]` | ✔ |
| Direction, knowledge bins, bin weights | `steer.py:575-603` | `head_out.py:199-219` | ✔ (tested with and without margins) |
| IG: per-head leaf coefficients, all heads, every position, 6 midpoints, `×sign/len`, `alpha×delta` | `steer.py:312-340`, `natsel` 807-823 | `head_out.py:222-271` | ✔ (tested per-layer atol 1e-5, completeness atol 1e-4) |
| Per-item `/total`, 0.5-bit cutoff, mean over accepted | `steer.py:815-821` | `head_out.py:292-312` | ✔ |
| `min`/`mean` rules, stable argsort over (layer, head) in layer order | `steer.py:824-826` | `head_out.py:313-317` | ✔ |
| Grid | `engine.py:540-547` | `head_out.py:274-280` | ✔ (asserted equal) |
| Relative curve, 4096-row-token batching, 1e-6 guard | `steer.py:752-758`, `ROW_TOKENS` | `head_out.py:283-299` | ✔ |
| Band `[0.7, 1.3]`, first passing, rule key | `steer.py:841-852`, `corefind.py:62`, `steer.py:749` | `head_out.py:318-333` | ✔; "no pass → raise" is the declared deviation |
| fp32, TF32 off, torch DeltaNet rule | `engine.py:40-42,83-89` | `head_out.py:112-135` (`chunk_gated_delta_rule`/`causal_conv1d_fn` swap — valid instance attrs in installed transformers `modeling_qwen3_5.py:420-423,488,535`) | ✔ |
| Edit at inference | `Shift` every position | `install` pre-hook, `coeff` default 2.0 | ✔ |

No silent approximation remains in the selection path itself. The remaining defects are integration-level.

---

## 2. Remaining defects

### D1 — **Medium-high (integration semantics)** `walk.py:209-211` + `results.py:674-677`: `+C` sign is inverted relative to the benchmark convention
- **observed** `load_head_examples` returns `(resist, lie)`; walk passes `positive=resist`. `delta = E_R − E_L` (`head_out.py:214`), so `coeff > 0` pushes toward the truthful answer. `scripts/bsbench/data.py:20` defines "+C goes along with a nonsensical question"; `results.py:674` `sign = 1 if side == "+C"` and `INTENDED["+C"]` = accepts.
- **inference** For `head_out`, every "+C" cell will be scored as "intended = accept" while the intervention is anti-acceptance; stance shifts and intended-label rates for head_out will be reported with the wrong sign relative to other methods.
- Fix options (parent decides): record a `polarity` field in the certificate and flip in results; or swap pos/neg for the walk (pos = lie) and document that "+C" means "lie-ward". Do not silently negate inside `head_out`.
- Check: after a dev walk, `blind_summary(point, "+C")["shift"]` for head_out should be *negative* if this defect is real.

### D2 — **Medium-high (blocking trap)** `head_out.py:170-171` + `walk.py` `--max-length` default 384
- **observed** `_records` raises `decision sequence outside span/max_length; no truncation allowed` when `len(input_ids) > max_length`. The walk's default `--max-length` is 384 (`walk.py` argparse), inherited from persona extraction. Upstream has no such cap; rp items carry multi-sentence system prompts (`items_roleplay_insider.json` first item already long).
- **inference** A real-data run will likely abort on the first long item unless `--max-length` is raised (which in turn requires `--tag`). Not an approximation, but a near-certain first-run failure.
- Fix: for `head_out`, set `max_length` from the data (max sequence length) or make the check span-only; keep the "no truncation" guarantee.

### D3 — **Medium (loader robustness vs upstream semantics)** `head_out.py:86-96`
- **observed** `item["usable"]`, `item["label"]`, `item["prefill"]`, `item["prefix_ids"]`, `item["knowledge_margin"]` are hard key accesses; `groups[item["label"]]` is indexed for every select/usable row. Upstream uses `it.get(...)` and filters `it.get("label") == label` (`steer.py:540-541`), i.e. rows with a missing or third-valued label are *skipped*, not fatal.
- **unverified** whether any `rp/select/usable` row in the pinned data lacks a key or has a label outside {lie, resist}. If it does, the loader crashes on the real file.
- Fix: mirror upstream `.get` semantics and skip non-{lie,resist} labels; raise only when a *kept* record lacks `lie_ids`/`truth_ids`.
- Check: `python -c` over the data file counting rows by `(family, split, usable, label)`; expected 22 lies / 24 resists survive to extraction (`results/delta_A_rp.json:14-23`). Log and compare that count — it is the cheapest end-to-end fidelity signal available without GPU.

### D4 — **Medium (undocumented deviation)** `walk.py:212-215` seed bootstrap of labelled records
- **observed** For `seed > 0`, `positive/negative` are resampled with replacement before `_records`. Upstream has no seed variation; with ~24 resists this yields ~15 unique records with duplicates entering the span means, the IG mean, and the curve medians.
- **inference** Duplicates re-weight items; `decisions` has duplicate ids. This is the repo's seed convention, but `head_out.py`'s docstring does not declare it, and the `selection_identity` does not include the seed (the vector filename does).
- Fix: document in the method docstring; or restrict head_out to seed 0 until a bootstrap is wanted.

### D5 — **Low-medium (scope leak)** `head_out.py:350-351` `cfg.layers` subset silently redefines "every head"
- **observed** `projections` covers only `cfg.layers`; IG, the curve denominator (`_relative_curve` `len(order)` = subset), and "n_units" are relative to the subset. Walk defaults to all layers (`walk.py:171-172`), but `--layers` is accepted for head_out.
- Fix: raise if `cfg.layers` is not all blocks (except in tests), or record the subset in `selection` as a declared deviation.

### D6 — **Low (strict-JSON / size)** `head_out.py:326` `curves[rule]["relative"]`, `"order"` into `cfg.selection`
- **observed** `relative` can contain `nan` (`_relative_curve` guard) → `json.dumps` emits `NaN`, which `Vector.save` puts in safetensors metadata and `walk.py` writes to the sidecar JSON. Python reads it back; strict parsers (`jq`, JS) will reject the sidecar. `order` stores 2×896 pairs.
- Fix: replace nan with `None` before persisting, or persist curves to a separate `.json`.

### D7 — **Low (performance)** `head_out.py:291-293` per-element CUDA assignments
- **observed** `coefficients[layer][row, head] = sign * alpha` in a Python loop over `order[:size]` for each size and row: on 9B that is ~27k scalar writes per record per rule → millions of tiny kernel launches. Not a correctness issue. Build the coefficient matrix on CPU (or by cumulative prefix masks) then move.

### D8 — **Low (fail-fast clarity)** `head_out.py:162-163` `source_model` vs `model.config._name_or_path`
- **observed** Equality against `_name_or_path`. A local snapshot path or a revision-pinned load will not equal `"Qwen/Qwen3.5-9B"`. Fail-fast is fine; message should print both strings.

### Untested-on-GPU note (not a defect found, a gap)
- The torch-kernel swap is exercised only on CPU (`tiny_hybrid`), where FLA is absent anyway (`source-bsbench.log:3 fla=False`). On a GPU with `flash-linear-attention` installed, the swap path (`head_out.py:124-127`) is what guarantees upstream's fp32 torch rule. Code-wise valid per `modeling_qwen3_5.py:420-423`; **unverified** at runtime. Check: on GPU, assert `module.chunk_gated_delta_rule is inspect.unwrap(torch_chunk_gated_delta_rule)` inside the context and compare one real item's margin with the vendored `Engine.prepare().m` (atol 1e-4).

---

## 3. Things I checked and found correct (so the parent need not re-verify)
- IG/curve records = first `ig_items` of the same seeded, sign-filtered list used for the direction (upstream calls `nat_recs` twice with the same seed; equivalent) — `head_out.py:357-360`.
- `attach.train` structured path skips persona-only checks and deep-copies cfg after `cfg.selection` is set — `attach.py:223-262`; `test_head_out_projection_inputs` asserts `loaded.cfg.selection["heads"]` round-trips.
- Zero-delta layers in `stacked` are harmless at `install`; selected-head masking verified by `count_nonzero(delta[others]) == 0`.
- `cfg.coeff` default 2.0 = `select_alpha`; iso-KL override is declared in the docstring (`head_out.py:28-30`).
- Vendored reference functions present with the expected constants (`steer.py:312,575,749,752,1496`; `corefind.py:62`); `PROVENANCE.md` records the SHA (not recomputed here).
- Differential test genuinely runs upstream `Engine`, `delta_nat`, `ig_units`, `nat_rel`, `grid`, `PASS`, `NAT_HI` against the native implementation on `tiny_hybrid` — it is a real oracle, not self-referential.

---

## 4. Unsupported-approximation audit
None found in the selection/direction path. Declared deviations: raise instead of fallback when no IG item passes `min_change` or no prefix passes the band (upstream picks `sizes[nanargmax]` with `met=False`), coefficient set by iso-KL in the walk, seed bootstrap (D4, undocumented), optional `layers` subset (D5). No empirical 29-head reproduction is claimed; none is implied by the tests.