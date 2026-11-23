#!/usr/bin/env bash
# Render the two new PNGs, not the archived files. -- PI/OpenAI
set -euo pipefail
O=outputs/20261122_slow_modes/direct-training/vjp-long-dev-v1
S=/workspace/2026/slow-modes
sha256sum -c "$O/original-figure-sha256.txt"
test ! -e "$S/docs/figures/dose_sweep_main_v2.png"
test ! -e "${O%/*}/dose-sweep-all/dose_sweep_main_with_vjp_long.png"
uv run --no-sync --extra benchmark python scripts/scratch/plot_dose_sweep_all_methods.py --main --vjp-long-v1
uv run --no-sync --extra benchmark python scripts/scratch/plot_dose_sweep_all_methods.py --main-no-title "$S/docs/figures" --vjp-long-v1
sha256sum -c "$O/original-figure-sha256.txt"
