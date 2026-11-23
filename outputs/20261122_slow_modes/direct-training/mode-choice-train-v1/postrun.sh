#!/usr/bin/env bash
# Collect and judge only a complete, gate-passing Stage 1. -- PI/OpenAI
set -euo pipefail
O=outputs/20261122_slow_modes/direct-training/mode-choice-train-v1
L="$O/modal-pad-fixed.log"
export R=domain/mode-choice-train-v1-pad-fixed D="$O/mode-choice-train-v1-pad-fixed"
for ((i=0; i<250; i++)); do
    grep -q "PERSONA_RELEASE_TRAIN_COMPLETE $R" "$L" && break
    if grep -qE 'Stopping app - uncaught exception|App failed' "$L"; then
        echo 'Modal stopped with failure; no Jev'
        exit 2
    fi
    sleep 15
done
grep -q "PERSONA_RELEASE_TRAIN_COMPLETE $R" "$L"
grep -q 'MODE_CHOICE_ROUTING_ZERO_GATE_PASS protocol=short' "$L"
grep -q 'MODE_CHOICE_ROUTING_ZERO_GATE_PASS protocol=long' "$L"
mkdir "$D"
# Named files avoid provider CLI glob behavior. No activity at the judge until all are present.
{
    printf '%s\n' complete.json checks.json short-bare.json long-bare.json
    for p in short long; do
        for i in {00..10}; do
            printf '%s\n' "$p-dose-$i.json" "$p-reference-$i.json"
        done
    done
} | xargs -P 6 -I% bash -ec 'uv run --no-sync --extra benchmark modal volume get steering-lite-bsbench-v3 "$R/$1" "$D/$1"' _ %
uv run --no-sync --extra benchmark modal billing report --start 2026-11-23 --end 2026-11-24 --show-resources --json |
    jq -e '[.[] | select(.object_id=="ap-gsNjeod9Uik3OzyBijjDJ3")] | select(length>0)' > "$O/modal-charge-pad-fixed.json"
jq -s -e '([.[][]|.cost|tonumber]|add)<3' "$O"/modal-charge*.json >/dev/null
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 uv run --no-sync --extra benchmark python -u scripts/scratch/jev_persona_release.py "$D" --out "$O" --rate 2>&1 | tee "$O/jev-pad-fixed.log"
uv run --no-sync --extra benchmark python "$O/summarize_train.py" "$D" "$O"
