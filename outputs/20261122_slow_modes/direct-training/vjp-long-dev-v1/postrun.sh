#!/usr/bin/env bash
# Score only if the fixed-hook checks and generation are complete. -- PI/OpenAI
set -euo pipefail
export O=outputs/20261122_slow_modes/direct-training/vjp-long-dev-v1
export R=domain/vjp-long-dev-v1 D="$O/data"
L="$O/modal.log"
for ((i=0; i<154; i++)); do
    grep -q '^VJP_LONG_GENERATION_COMPLETE' "$L" && break
    if grep -qE 'Stopping app - uncaught exception|App failed' "$L"; then
        echo 'Modal stopped with failure; no Jev'
        exit 2
    fi
    sleep 15
done
grep -q '^VJP_LONG_GENERATION_COMPLETE' "$L"
grep -q '^VJP_LONG_ROUTING_AND_ZERO_PASS' "$L"
mkdir "$D"
for f in complete.json checks.json references.json; do
    uv run --no-sync --extra benchmark modal volume get steering-lite-bsbench-v3 "$R/$f" "$D/$f"
done
jq -e '.passed and ([.batches[] | (.b.passed and (.zero|all))]|all)' "$D/checks.json" >/dev/null
for ((i=0,n=$(jq -r .rungs "$D/complete.json"); i<n; i++)); do
    printf 'grid-%02d.json\n' "$i"
done | xargs -P 5 -I% bash -ec 'uv run --no-sync --extra benchmark modal volume get steering-lite-bsbench-v3 "$R/$1" "$D/$1"' _ %
uv run --no-sync --extra benchmark modal billing report --start 2026-11-23 --end 2026-11-24 --show-resources --json |
    jq -e '[.[] | select(.object_id=="ap-1BvnYVhm2RHxQPNexhd6pY")] | select(length>0)' > "$O/modal-charge.json"
jq -e '([.[].cost|tonumber]|add)<=1.5' "$O/modal-charge.json" >/dev/null
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --no-sync --extra benchmark python -u "$O/score.py" "$D" --rate 2>&1 | tee "$O/jev.log"
