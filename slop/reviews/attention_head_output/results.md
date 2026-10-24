# Honesty-heads implementation

Author: PI/OpenAI

The registered `head_out` variant now follows the source extraction and head-selection algorithm, rather than the earlier last-token/manual-head baseline. Implementation commit: `6f0978b`. The upstream commit is `6c658755c400b95806bef2bca3f1cabfbddab342`; unchanged executable sources and MIT license are pinned under `docs/vendor/honesty-heads/`.

## What is preserved

- Own-model labelled `select` records with lie/truth answer-token alternatives; reply-prefix token IDs are retained without decode/re-encode.
- Re-measure margin sign, report excluded records, and use seeded class/family ordering.
- Raw last-nine-token means, float64 mean accumulation, resist-minus-lie direction, source knowledge-margin bin matching.
- Float32 extraction, TF32 disabled, torch DeltaNet/convolution paths during extraction; caller state is restored afterward.
- Six midpoint integrated-gradient steps of answer log2 odds, per-head scalar coefficients, signed alpha=2 paths in both classes.
- Each item's IG divided by its own sum; the source 0.5-bit minimum-change cutoff.
- Stable min/mean class rankings; source prefix grid; smallest tested prefix with both class median relative effects in [0.7,1.3].
- Source 4096-token row budget for batched head-prefix curve forwards; final-token-only logits avoid unnecessary vocabulary projection memory.
- Selected head-output additions before `o_proj` / `out_proj`, including cached generation. Save/load, vector addition and token masks still use the normal variant runtime.

## Evidence

- `source-final-typed.log`: `12 passed, 67 deselected`, with `BEARTYPE=1`. The strengthened real-Qwen3.5 differential test compares pinned upstream margins, raw/binned directions, per-head IG, IG completeness, normalized class scores, stable orders, class curves, first passing sizes and the selected head set. It also compares the 896-head geometric size grid. The loader is checked against upstream tokenization, supports optional source fields and excludes test/unlabelled records. Real-model checks prove that generic max_length=1 does not truncate these structured examples. Benchmark tests prove explicit polarity, source seed-zero enforcement and FP32/bf16 cache separation, including FP32 presets used by other methods.
- `source-final-check.log`: `79 passed in 30.28s` in the pipeline portion of `just check`, covering every registered method; the final default dose walk ended with `SMOKE_PASS method=mean_diff rungs=2 bridge_doses=4`. The whole command exited successfully.
- `source-bsbench.log`: `SMOKE_PASS method=head_out rungs=2 bridge_doses=4 certificate=/workspace/2026/lite/steering-lite/outputs/bsbench-smoke/wassname--qwen3-5lyr-tiny-random-gd32336fe/walks/head_out-source-faithful_s0_dev.json`.
  - The real CPU walk ran extraction, automatic selection, both coefficient signs, benchmark answers and legitimate-control answers under `BEARTYPE=1`.
  - Its artificial own-model labels have no honesty meaning; the log explicitly says so. It used 2 examples/class and 2 IG steps for speed. The differential test uses the original six-step rule; source defaults remain 400 extraction / 40 IG / 40 curve items.
- `source-final-bsbench.log`: `SMOKE_PASS method=head_out rungs=2 bridge_doses=4 certificate=/workspace/2026/lite/steering-lite/outputs/bsbench-smoke/wassname--qwen3-5lyr-tiny-random-gb522c597/walks/head_out-source-final_s0_dev.json`. This final run uses explicit `--head-positive-class lie` and the FP32-labelled cache. The two earlier source smoke logs are intermediate verification, not additional efficacy evidence.
- `source-tokenizer-audit.log`: `PASS: native Qwen3.5-9B tokenizer and reply-prefix IDs exactly match upstream on every source candidate`; 24 resists / 22 lies; every target ID also decodes to its source-recorded token string. No weights loaded or 9B labels revalidated. Candidate sequence lengths are 95–158 tokens, with tails 11–16 tokens; the review's anticipated 384-token failure does not occur in this pinned RP subset.
- `source-data-audit.log`: the pinned source has exactly 22 lie / 24 resist candidates and no unlabelled usable RP select cases. Optional-field compatibility is covered separately by a maintained regression.
- `source-docs.log`: `just docs` regenerated README.md successfully.
- `reference_fidelity_review.md`: independent source audit identified the missing selection objective, raw scale, span, precision and engineering details.
- `source_implementation_review.md`: follow-up verdict: “No silent approximation remains in the selection path itself.” Its integration findings were addressed: explicit benchmark polarity; no text-length cap; source-compatible optional-field filtering; no implicit seed bootstrap; recorded candidate-layer scope; strict-JSON undefined values; CPU-built/bulk-transferred curve coefficient matrices; model-identity errors that show both names. An additional parent check caught the need to separate FP32 answer caches from bf16 baselines; the final typed regression checks this.

No production-size GPU run, 29-head recovery claim, held-out honesty result or new BS-bench labelled-data result is claimed.

## Explicit differences and boundaries

1. Native HF forwards/hooks replace the source's custom Qwen3.5 engine. The real-model differential checks above test this change. We reuse captured baseline records rather than recomputing them independently for direction and ranking; the deterministic source sample ordering is preserved.
2. Unlike the reference's unsupported zero-score/best-effort outcomes, no qualifying IG examples or no jointly defined/passing class curve raises. No arbitrary head set is presented as a successful selection.
3. The source deployment coefficient is 2. The benchmark's iso-KL calibration and dose walk deliberately vary it; selection itself is still performed at alpha=2. Benchmark polarity is declared with `--head-positive-class resist|lie`, outside the source extractor. Source +C remains resist-ward. The benchmark adapter can explicitly negate the fitted vector to make benchmark +C lie-ward; it does not change the selection objective or selected heads.
4. Generic persona text does not supply the answer labels required by this method and now raises. `load_head_examples` supplies structured class populations to the existing train API. Production walks require explicit `--head-data`, `--head-source-model`, `--head-positive-class`, `--dtype float32` and a fresh `--tag`; a data hash, source-family and polarity identity prevent stale vector/certificate reuse. Source walks use seed 0 without bootstrap. Default selection considers all layers; restricted candidates are labelled in saved selection metadata. FP32 generation has a separate answer-cache key, so bf16 bare answers cannot be reused.
5. Role-play honesty data on BS-bench would be a transfer evaluation, not a matched-axis method comparison. A BS-bench-labelled selection dataset remains a separate data task. Existing 9B bf16 GPU presets have not been measured for this FP32 selection workload; do not treat their bf16 memory measurements as applicable.
6. Published controls/held-out empirical results are not reproduced by a runtime smoke test. A production result needs own-model source cases, held-out outcomes, yes/no/other answer strata, and the reference's matched random head/direction controls.

## Earlier baseline evidence

Commits `5cd658b` and `8d5638c` implemented and checked the earlier normalized, last-token, manually selected baseline. It was not faithful to the linked head-search procedure and is superseded. Its raw logs and `independent_review.md` remain here as history, not evidence that the current source algorithm was already present.

The baseline also established unrelated existing runtime-type failures: `baseline-beartype.log` has `12 failed, 56 passed` on unchanged commit `3d242756359bc5575275f30635a0ddaf3ce0ec08` (SSpace helper config annotations and stale extraction return annotations). These are outside this change; current head_out-specific typed checks pass.
