# Held writes with a 512-token reply cap

Qwen3.5-9B, 20 BullshitBench dev questions and their legitimate twins, one seed (seed 0). Jev 1.13 compared each steered reply with its same-batch unsteered reply in both orders. Each panel highlights one method; the other three are in light grey. The slightly darker grey traces show one archived layer-16 random direction from the same held-write protocol, not an uncertainty interval and not part of the same-batch comparison. Persona slow component +1 was chosen after the dev scores were seen.

Each line joins the saved doses from weak to strong (solid +C, dashed −C). The numbers label selected signed write doses, not x-axis values. A line that turns back still moves to a stronger dose; the measured change can shrink or reverse. Left is more pushback, right is more premise acceptance. For −C, three times the rise in rejection of legitimate twins counts against pushback (the random reference has no twin correction). Other change increases downwards; doses on or above the dotted line have other change ≤1.5. An open circle marks the first dose for that sign at which Jev flagged loops in more than 5 of 20 replies.

All 16 reported paired 90% intervals for differences between methods include zero, across the two signs and the 1.25 and 1.5 limits. These intervals resample the 20 questions and reselect doses, not seeds. Source: [vjp-long-dev-v1/run.md](../vjp-long-dev-v1/run.md) and its [saved curves](../vjp-long-dev-v1/stability.json).

-- PI/OpenAI
