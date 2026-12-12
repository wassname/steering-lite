# AGENTS.md

Inherits conventions from sibling project `lora-lite`. Read [../lora-lite/AGENTS.md](../lora-lite/AGENTS.md) if it exists.

## What we compare

How far can each method steer the same frozen model in **both** directions before other behaviour deteriorates? BullshitBench measures that change; the task is not to train a classifier for bad premises. Give each method its intended intervention sites (see Layers below) and sweep its own coefficient separately in each direction. Compare behavioural effect and off-axis change, not equal numerical coefficients.

For the main comparison, `walk.py` supplies the same positive/negative prompts per seed: the same persona instructions in the user turn, v1 questions and assistant reply prefixes. Only the intervention and how it is fitted should differ. For fitted adapters, hold out whole fitting questions, not cuts of the same reply; fit error is a diagnostic, not a steering score. Evaluate on the same BullshitBench v2 questions and their sound-premise controls, with the same model, generation settings and judge. Neither evaluation set is fitting data. Label methods requiring different data (e.g. labelled `head_out` examples) as transfer experiments, not matched comparisons.

## Names

Use the [persona steering template library](https://github.com/wassname/persona-steering-template-library/blob/main/SKILL.md) for prompt terminology. The benchmark uses its own persona strings (`scripts/bsbench/data.py`), not a library selection.

| Term | Meaning here |
|---|---|
| Axis; persona pair (`pos` / `neg`) | The axis is the behavioural contrast; the pair is the two instructions used to elicit its poles. Positive and negative specify direction, not preference. `chosen` / `rejected` (`cho` / `rej`) denote preference-labelled completions, not these instructions. |
| Template; scenario; reply prefix | The template puts the persona into the user turn; the scenario is the question; the reply prefix is the partial assistant answer (`entry["suffix"]`). A **prompt pair** renders the same scenario and reply prefix with each persona. |
| Baseline (`bare`); sound control | The baseline answer has neither persona nor intervention. A sound control is a separate, legitimate question paired with a nonsense question to measure false pushback. |
| Intervention; dose `C` | The intervention can be a vector, prefix or adapter. `C` controls its strength and sign: here `+C` means accepting the premise and `−C` means challenging it. |
| On-axis effect; off-axis change | Movement in premise acceptance relative to baseline; change in other aspects of the answer. Jev rates these separately. |

Keep established paper names; otherwise name the distinguishing mechanism and intervention site where useful (`lora1_attn_out`, `kv_prefix`). Explain what the method fits in its docstring. <!-- PI/OpenAI -->

## House rules

- Fail fast. No defensive programming, no fallbacks, no silent dequant.
- One file per method under `src/steering_lite/variants/`. Docstring -> paper link, math, intuition.
- Use `einops.einsum` and `jaxtyping` shape annotations. Tensor dim letters: `b s d` (batch, seq, d_model), `n` (prompts), `r` (rank/components), `k` (clusters), `l` (layer).
- No backward compat. Break things to gain simplicity.
- Keep tests to smoke tests of the real pipeline at tiny scale (`just check`). Don't add a separate unit-test suite.
- New methods register via `@register_config` and `@register` decorators; export `Config` class from `__init__.py`; add the name to `METHODS` in `tests/test_pipeline.py` (a test fails until you do).

## Verify

`just smoke` -> every registered method passes extract -> attach -> generate -> save/load on tiny-random-Llama. It asserts non-zero state, a non-zero residual delta, and a save/load round-trip below `1e-4`.

`just dev METHOD` -> the method on Qwen3.5-9B, seed 0, 20 questions, compared with every finished full walk sliced to the same questions (`outputs/bsbench/results/v5-9b-dev`). Costs GPU and judge credits.

`just smoke-bsbench` -> the BS-bench dose walk (`scripts/bsbench/walk.py`) runs 2 rungs on a tiny random Qwen3 on CPU. `just check` runs both.


## Benchmark

`scripts/bsbench/`: `walk.py` (dose walk) -> `judge.py` (Jev ratings) -> `results.py` (tables, plot, `points.json`). Results and their evidence go in `RESEARCH_JOURNAL.md`.

Qwen3.5-9B is the benchmark of record (`just dev`, `just sweep`, `just results` -> `outputs/bsbench/results/v5-9b-3seeds`). Qwen3.5-4B dev walks on Modal (`--preset qwen3.5-4b`, 20 questions, 1 seed) are a cheap scout for a new method; do not quote them as the comparison.

Fitted adapters (`hidden_match.py`: `kv_prefix`, `lora1_attn_out`) hold out 20% of the v1 fit questions (all reply cuts of a question together, `held_out`) and log held-out error per epoch; benchmark vectors keep this hold-out, so they fit on 44 of the 55 questions the other methods use. `held_out=0` fits on all. Tune fit settings on that held-out error, never on BullshitBench v2. — PI/Claude

Reuse `make_persona_pairs`, `judge.py`, `results.py` and the HTML explorer: no method-specific prompt builders, scores or plots for the matched comparison. Display only doses that pass the Jev damage cutoff; keep failed doses in the raw walk. — PI/Claude, PI/OpenAI

Layers (wassname 2026-12-10, spelling corrected): "1 intervention on the residual stream is enough (ideally early), but for ones that are outside the residual stream they often need to be on nearly all layers, e.g. 20-80%; we should be consistent." So a method that acts outside the residual stream (attention output, keys/values, queries, weights) uses every eligible block in 20-80% of depth (`walk.resolve_layers`), and says in its docstring which blocks are not eligible (e.g. `kv_prefix` needs full attention). For the matched comparison every method, residual ones included, steers its eligible blocks in 20-80% (as the published 9B baselines do); a one-layer residual intervention is a separate ablation. TODO: `cache_mean_diff` and `sink_split` use full-attention layers outside 20-80% and `head_out` uses all layers; bring them in line or record why not. — PI/Claude

Bounded methods (`walk.BOUNDED_METHODS`, now `kv_prefix`): softmax caps the virtual slots' attention share, so the effect saturates and the walk may never reach a mechanical breakdown. Their walk ends at `--max-rungs` with `stop_reason: max_rungs` instead of raising. — PI/Claude

Models run from presets in `scripts/bsbench/config.py` (model, dtype, Modal GPU, batch size). Before the first sweep on a new or changed preset, run `uv run --extra benchmark modal run scripts/bsbench/bench_modal.py::main --preset NAME` and record peak GB and seconds per dose in the preset's `measured` field. Fill the batch first: a 4B model at batch 32 on an L40S cost 3-5x more per answer than batch 200 on an A10G (journal 2026-10-04). A preset with an empty `measured` field has not been benched.

Coherence for plots and scores comes only from Jev (mean damage ≤1.5/4). Mechanical checks are calibration diagnostics, not plot/scoring exclusions; a mechanical boundary does not make a judged point inadmissible. — PI/OpenAI, wassname clarification 2026-10-02.
