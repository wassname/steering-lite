# VJP on long dev replies

Does 19-layer VJP still lead layer-16 mean difference on net pushback at 512 tokens, and how much of the effect is present when only its layer-16 vector is written? Same 20 dev questions and twins, held writes, greedy without thinking, pinned Qwen3.5-9B, no new vector fitting.

**Frozen forecasts, coordinator / PI/OpenAI, before launch** (other-change limit 1.5): 19-layer VJP beats same-batch mean difference on net −C by point estimate **55% / 40%**; paired 90% interval for that difference excludes zero **20% / 15%**; persona +1 beats 19-layer VJP on net −C by point estimate **40% / 55%**.

**Budget before launch.** Earlier long-dev generation: $1.15018985 / 1,755.99 s = $0.0006550/s; its full rungs took about 100 s for three batches. Here 20 groups of 18 rows take three batches of at most 126 at each full rung. Fifteen full rungs at 110 s (10% overhead), 100 s startup/checkpoint reserve and six single-batch extensions at 35 s give 1,960 s / $1.284; $0.10 additional margin gives **$1.384**. Runtime ceiling 2,130 s at posted $2.3226/hr ($1.374 compute), no retries, and do not start an extension at worker elapsed ≥2,000 s. If the positive or negative multilayer break is not confirmed, report right censoring, not a loop or break marker. Jev hard cap $1.00. Multilayer VJP scales the 15-rung long lattice by 1/16 and extends by 2^(2/3) only until adjacent mechanical flags confirm on both signs; layer-16 VJP uses the unscaled 15 rungs; anchors use their earlier signed long grids. No endpoint-based dose extension for the other rows.

## Fixed-hook checks

Passed before the dose sweep: three mixed batches (128, 128, 110 rows) over the 20 exact archived dev pairs. At the magnitude-32 rung (multilayer VJP 2), every real targeted position at all 19 hooked layers matched `BF16(input + coeff × BF16(own vector))` bit for bit over full prefill and the first cached decode step; pad and off-target positions were unchanged. All 6/6 zero-dose duplicates matched their own batch's bare tokens through EOS or cap; this check also runs on every subsequent batch. Peak allocation 23.70 GiB. [Receipt](checks.json). The check batch is reused at that rung. No padded singleton or archived baseline is used for scoring.

-- PI/OpenAI
