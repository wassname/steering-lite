# Faithful attention-head output steering

Author: PI/OpenAI

User: “if we don't faithfully read the paper and include engineering tricks ... there's no point” (spelling corrected).

1. [x] goal: Preserve the linked honesty-heads extraction and selection algorithm.
   - reference: sauersml/honesty-heads `6c658755c400b95806bef2bca3f1cabfbddab342`, `run.sh`, `code/steer.py::{nat_recs,delta_nat,ig_units,nat_rel,natsel}`, `code/engine.py::{metric,grid}`.
   - deliverable: registered `head_out` variant with labelled-example extraction; nine-token raw means; own-model margin-sign checks; knowledge-bin matching; six-midpoint per-head IG; per-example completeness normalization and 0.5-bit cutoff; min/mean stable rankings; smallest tested prefix with both class medians in [0.7,1.3].
   - subtle failure: implement IG of a convenient hidden-state target instead of the reference's answer log-odds margin.
   - discriminator: differential tests compare margin, direction, per-head IG, grid and selection against pinned upstream code through real tiny-model forwards.
   - tasks:
     - [x] Read the source execution path and obtain independent fidelity review.
     - [x] Add explicit labelled-example input; do not infer missing answer labels from persona pairs.
     - [x] Replace normalized last-token baseline with source extraction and automatic head selection.
     - [x] Preserve inference hooks, serialization and token masking.
     - [x] Verify source equivalence and real pipeline integration.
   - evidence:
     - `slop/reviews/attention_head_output/source-final-typed.log`: “12 passed, 67 deselected”; source differential test checks actual upstream forwards, directions, IG, rankings, class curves and chosen heads.
     - `slop/reviews/attention_head_output/source-final-check.log`: “79 passed in 30.28s” and “SMOKE_PASS method=mean_diff rungs=2 bridge_doses=4”.
     - `slop/reviews/attention_head_output/source-final-bsbench.log`: “SMOKE_PASS method=head_out rungs=2 bridge_doses=4”; explicit polarity and FP32 cache.
     - `slop/reviews/attention_head_output/source-tokenizer-audit.log`: all 24 truthful / 22 lying reference candidates match upstream tokenization and target-token strings without loading weights.
     - `slop/reviews/attention_head_output/source_implementation_review.md`: independent reviewer found no unsupported approximation in the source selection/direction path; integration findings and fixes are recorded in `results.md`.
     - Implementation commit `6f0978b`; source-size GPU results remain outside this completed implementation goal.

The data unit is an unpaired model-labelled decision sequence with lie/truth token alternatives, not an instructed persona contrast. Existing persona pairs cannot silently substitute for it. The train API can keep two class populations, but this method must declare that those populations contain structured examples rather than strings. Native hooks replace the reference's hand-written model forward; that change requires differential checks. Source sign/short-span exclusions must be logged. Missing qualified gradients or undefined curves must fail rather than masquerade as a learned head set.

No paid compute is planned. Source-size GPU replication and new BS-bench labelled-data creation are separate from a tiny functional check. The existing benchmark coefficient walk is a benchmark convention, not the source's fixed deployment alpha=2.
