#!/usr/bin/env bash
set -euo pipefail
export O=outputs/20261122_slow_modes/direct-training/vjp-long-dev-v1
export R=domain/vjp-long-dev-v1 D="$O/data"
A=ap-Cb3rTALk0ifDItE6ohJ6nn
uv run --no-sync --extra benchmark modal app logs "$A" --timestamps > "$O/modal-resume-remote.log"
uv run --no-sync --extra benchmark modal volume ls steering-lite-bsbench-v3 "$R" > "$O/remote-volume-final.txt"
grep -qx "$R/complete.json" "$O/remote-volume-final.txt"
for f in complete.json checks-resume.json; do
    uv run --no-sync --extra benchmark modal volume get --force steering-lite-bsbench-v3 "$R/$f" "$D/$f"
done
jq -e '.passed and .gate and ([.batches[]|.b.passed and (.zero|all)]|all)' "$D/checks-resume.json" >/dev/null
for ((i=5,n=$(jq -r .rungs "$D/complete.json"); i<n; i++)); do
    printf 'grid-%02d.json\n' "$i"
done | xargs -P 6 -I% bash -ec 'uv run --no-sync --extra benchmark modal volume get steering-lite-bsbench-v3 "$R/$1" "$D/$1"' _ %
sha256sum -c "$O/prefix-sha256.txt"
sha256sum -c "$O/judge/ratings-first-five.sha256"
echo 'Downloaded completed sweep; the original five rungs and ratings are untouched.'
