# Mode choice · held writes, TRAIN only

Does selecting on paired reply-token read coordinates improve net pushback beyond the saved +1 anchor, does a lag-weighted direction beat layer-16 mean difference, and does VJP retain its advantage with only the layer-16 write?

**Forecasts, frozen before launch** (coordinator / PI/OpenAI): top-3 passes the plan's test against +1, **35% / 30%**; Way 2 k=16 passes against layer-16 mean difference, **30% / 40%**; VJP layer 16 alone reaches at least half of the 19-layer row's best short net −C under other-change 1.25, **50% / 30%**; any one slow row beats layer-16 mean difference on net −C at both protocols by point estimate, **60% / 55%**. The first two tests require a short net −C difference ≥0.15 at cap 1.25, positive long net −C at cap 1.5, and short +C no more than 0.20 worse at cap 1.25. No forecast resolved.

## Checks and cost

- **Frozen inputs passed.** All four question IDs and texts, including all four twins, matched both archived TRAIN baselines. [Manifest](vectors/manifest.json) records the pinned revision, hashes of the input and all seven frozen safetensors, exact grid and layers. [Block-16 cosines](cosines-layer16.csv) and [stacked cosines](cosines-stacked-layers.csv) use BF16-cast write rows; the stacked comparison zero-fills blocks where a method has no write. The saved +1 is the rank-8 basis row used in the earlier TRAIN, not the separate archived −6 curve vector. The paired read fit selected `[+1,+4,+2]`; Way 2 independent half cosines were **.914/.895/.915** against a .85 floor, with condition number 22.64. Way 2 on 15 instruction-conditioned held pairs ordered 15/15, with lag-8 .797 vs .683 shuffle and lag-64 .637 vs .643 shuffle. The initial CPU validator incorrectly compared tensor dictionary iteration order with numeric layer order; it was corrected before upload to check the saved config's numeric order and exact tensor-key membership. No tensor or selection changed.
- **Short mixed-batch BF16 hook signs passed.** The first nonsense and twin, both signs at magnitude 0.5, moved every selected read in the intended direction for rows 1–3 on every tested real prefill and live cached decode position. Sign-oriented dot product ranges: +1 **0.1525–0.1567** (266 dots), top 3 **0.0895–0.1128** (798), Way 2 **1.4015–1.4410** (266). These are immediate $R\cdot\Delta h$ values, not read-back from unsteered replay or scores. Extra-layer hook selections in this mixed smoke were exclusively the 19-layer VJP row.
- **Stopped: short batch vs standalone failed.** With identical left-padded prompt tokens, the 120-row mixed smoke and the singleton agreed on the first three checked jobs but disagreed for persona +1 at **−0.5** on the first legitimate twin. Emitted token 4 is `1103` (` list`) in the mixed batch and `60445` (` prioritize`) alone. The check required exact tokens, not semantic similarity. The mismatch is consistent with batch-dependent arithmetic but does not establish its cause. The pre-existing Transformers docstring and PyTorch fast-path fallback warnings also appeared; no intervention method was replaced. [Raw preflight trace](checks.json) · [Modal log](modal.log). Full zero-dose and long preflight checks were not reached. No retries or changes to bypass the gate.
- **Revised gate (a) failed.** The controlled rerun reproduced the exact eight-token openings with the pinned BF16 model, the same padded input, and the same 120-row mix or true singleton. The logits of ` list` / ` prioritize` at token 4 were **23.875 / 23.500** in the mixed batch (margin **0.375**) and **23.250 / 23.500** alone (margin **0.250**). Both margins meet the <0.5 condition. The second candidate tied with an additional token in each layout (mixed: `2940` at 23.500; singleton: `37027` at 23.250); `topk` returned `prioritize` third in the mixed run. Regardless of how ties are counted, the full-vocabulary maximum absolute logit differences at tokens 1–3 were **5.3125, 7.3750, 3.59375**, all well above the required <0.25, despite the same greedy prefix. This confirms that the batch layout can flip a near-tied greedy decision; it does **not** establish that the discrepancy is confined to small arithmetic variation or rule out routing errors. [Exact logits and token trace](checks-revised-gate.json) · [Revised Modal log](modal-revised-gate.log).
- **Revised gates (b) and (c) not reached.** The proposed routing gate would inspect all 128 rows (112 interventions, eight mode-tagged zeros, eight bare) at the last real prompt position of each hooked layer on the preselected magnitude-32 rung (VJP all layers: 2). The token gate would compare each tagged-zero row with its bare duplicate inside the same mixed batch, at the full short and long caps. The gated sweep would use each dose's own in-batch bare replies, never the singleton or archive. There were no behavioral comparisons.
- **Cost.** Same 1,232 planned steered replies per protocol as the earlier $0.98102 / 1,489.84 s TRAIN, or $2.3705/hr measured. Using the full preceding time plus 50% time reserve and $0.10 startup reserve gave **$1.57** before the initial launch. Each attempt was one A100-40GB call, 2 CPUs, 16 GiB, 3,600 s provider timeout and no retries; even the revised job running to its timeout plus the first actual charge would stay below $3 at the measured rate. Provider billing exports: [first gate](modal-charge.json) **$0.05161406**, [revised gate](modal-charge-revised-gate.json) **$0.05032280** ($0.04549982 GPU, $0.00204966 CPU, $0.00277332 memory); **$0.10193686 Modal total, $0 Jev**.

## TRAIN endpoints (not measured)

Caps: short 1.25, long 1.5. Net −C is signed pushback minus 3 × the rise in legitimate twins rejected. A dash means no full sweep or judgment, not zero effect or a measured lack of admissible doses. Other change, loops of four, and unsteered text read-back are likewise unmeasured. Four questions and their twins are diagnostics, not estimates; no intervals.

| Write | Short +C | Short −C net | Long +C | Long −C net |
|:--|--:|--:|--:|--:|
| Persona +1 | — | — | — | — |
| Way 1 top 3 | — | — | — | — |
| Way 2 k=16 | — | — | — | — |
| Mean difference · block 16 | — | — | — | — |
| VJP residual · blocks 6–24 | — | — | — | — |
| VJP residual · block 16 | — | — | — | — |
| Random seed 0 · block 16 | — | — | — | — |

## Replies

No full replies at selected −C doses: no doses were selected. The sole divergent eight-token smoke opening was on the legitimate museum-label question: mixed, “The label should **list** the verified kiln”; standalone, “The label should **prioritize** the verified kiln.” Neither fragment establishes a change in pushback.

## What was not done

No full TRAIN sweep, zero-dose equivalence claim, text replay, Jev requests, cap comparisons, dev questions, or follow-up stage. To localize the failed one-case logit comparison, the next diagnostic would compare row-local pre/post-hook activations and layer outputs at the shared prefix, with and without the write, before considering any new sweep. It was not run.

### Reproduction record

The invocations reused the previous `release_train` Modal entrypoint, the TRAIN runner and `BatchGenerator`, with added sparse multilayer held writes and preflight gates. [Original patch](runner.patch) and [revised patch](runner-revised-gate.patch) are each against `2e3fba6`; they are retained for inspection, not installed on the branch. The pre-existing CPU smoke used the artificial square-circle question (not dev data); [it passed](cpu-smoke.log) before the original gate. Existing TRAIN scoring code `scripts/scratch/jev_persona_release.py` was not reached.

```sh
O=outputs/20261122_slow_modes/direct-training/mode-choice-train-v1
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=2 uv run --no-sync --extra benchmark python -u "$O/freeze.py"
PYTHONPATH=scripts/bsbench HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --no-sync --extra benchmark python -u scripts/scratch/smoke_persona_release.py
uv run --no-sync --extra benchmark modal volume put steering-lite-bsbench-v3 "$O/vectors" domain/mode-choice-train-v1-frozen
uv run --no-sync --extra benchmark modal run scripts/bsbench/run_domain_states_modal.py::release_train --frozen domain/mode-choice-train-v1-frozen --out domain/mode-choice-train-v1
uv run --no-sync --extra benchmark modal volume get steering-lite-bsbench-v3 domain/mode-choice-train-v1/checks.json "$O/checks.json"
uv run --no-sync --extra benchmark modal billing report --start 2026-11-23 --end 2026-11-24 --show-resources --json | jq '[.[] | select(.object_id == "ap-suXcp7qJZQqEr00gsunjHZ")]'
# Revised patch applied instead of the original; frozen vectors unchanged.
uv run --no-sync --extra benchmark modal run scripts/bsbench/run_domain_states_modal.py::release_train --frozen domain/mode-choice-train-v1-frozen --out domain/mode-choice-train-v1-revised
uv run --no-sync --extra benchmark modal volume get steering-lite-bsbench-v3 domain/mode-choice-train-v1-revised/checks.json "$O/checks-revised-gate.json"
uv run --no-sync --extra benchmark modal billing report --start 2026-11-23 --end 2026-11-24 --show-resources --json | jq '[.[] | select(.object_id == "ap-ndqIc4zoOkLmqvFha7hmV1")]'
```

-- PI/OpenAI
