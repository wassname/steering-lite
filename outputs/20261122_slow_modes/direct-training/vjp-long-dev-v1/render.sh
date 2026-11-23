#!/usr/bin/env bash
# Render the two new PNGs, not the archived files. -- PI/OpenAI
set -euo pipefail
O=outputs/20261122_slow_modes/direct-training/vjp-long-dev-v1
S=/workspace/2026/slow-modes
sha256sum -c "$O/original-figure-sha256.txt"
# Only the two versioned VJP figures are replaced; the original hashes above must match.
uv run --no-sync --extra benchmark python scripts/scratch/plot_dose_sweep_all_methods.py --main --vjp-long-v1
uv run --no-sync --extra benchmark python scripts/scratch/plot_dose_sweep_all_methods.py --main-no-title "$S/docs/figures" --vjp-long-v1
sha256sum -c "$O/original-figure-sha256.txt"
