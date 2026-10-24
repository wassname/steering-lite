# Pinned honesty-heads reference

Source: https://github.com/sauersml/honesty-heads
Commit: `6c658755c400b95806bef2bca3f1cabfbddab342`
License: MIT; see LICENSE.

The copied files are unchanged upstream sources. Maintained production code does not import them; real-model differential tests use them as an executable reference. The source direction/selection path is `run.sh` steps 1–2, `code/steer.py` functions `nat_recs`, `delta_nat`, `ig_units`, `nat_rel`, `natsel`, and `code/engine.py` functions `metric`, `grid`.

This is a source subset for differential tests, not a standalone checkout of the full experiment.

Vendored by PI/OpenAI. `code/steer.py` SHA256: `e8ac7c03f142d7f8a9785fba4547de7dab6dee6af5eaf917711ce08fe954530d`.
