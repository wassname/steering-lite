"""Adapt saved signed-scout replies to the standard BS-bench walk format. PI/OpenAI."""

import argparse
from collections import defaultdict
from pathlib import Path
import json

from data import GEN
from judge import CACHE, bsb_requests
from signed_scout import MODEL, _cached, _read, _write_rows

VARIANTS = {"kv_prefix_cal": "kv_prefix", "signed_lora_mid": "signed_lora"}


def write_walk(source, dest):
    replies = defaultdict(list)
    for r in _read(source / "answers.jsonl"):
        replies[r["method"], r["C"], r["set"]].append(r)
    bare = {k: {r["vignette"]: r for r in replies["bare", 0., k]} for k in ("bench", "control")}
    assert all(len(bare[k]) == 20 for k in bare)

    def answers(method, c, kind, path):
        rows = replies[method, c, kind]
        assert len(rows) == 20 and {r["vignette"] for r in rows} == bare[kind].keys()
        assert all((r["prompt"], r["bare"]) == (bare[kind][r["vignette"]]["prompt"], bare[kind][r["vignette"]]["bare"]) for r in rows)
        dest.joinpath(path).parent.mkdir(parents=True, exist_ok=True)
        _write_rows(dest / path, [dict(scenario=r["vignette"], prompt=r["prompt"], text=r["steered"]) for r in rows])

    folders = {"bench": "answers", "control": "answers_controls"}
    for k, folder in folders.items():
        answers("bare", 0., k, f"{folder}/bare/bare.jsonl")
    points = _read(source / "points.jsonl")
    (dest / "walks").mkdir(exist_ok=True)
    methods = sorted({p["method"] for p in points})
    for m in methods:
        method = VARIANTS.get(m, m)
        sides = {"-C": [], "+C": []}
        for p in sorted((p for p in points if p["method"] == m), key=lambda p: abs(p["C"])):
            c = p["C"]
            side = "-C" if c < 0 else "+C"
            paths = {k: f"{folder}/{method}_s0/{side}_C{abs(c)!r}.jsonl" for k, folder in folders.items()}
            for k, path in paths.items():
                answers(m, c, k, path)
            sides[side].append(dict(coefficient=abs(c), answers=paths["bench"], control_answers=paths["control"],
                                    breakdown_reasons=[], stats={"answers": 20}))
        cert = dict(method=method, source_variant=m, seed=0, model=MODEL, status="COMPLETE", cohort="dev", controls=True, sides=sides,
                    gen=GEN | {"pairs": "bsbench_v1"}, source=str(source))
        (dest / "walks" / f"{method}_s0_dev.json").write_text(json.dumps(cert, indent=2) + "\n")
    return bsb_requests([r for (method, _, _), rows in replies.items() if method != "bare" for r in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("scout", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    wanted = write_walk(args.source, args.dest)
    run_cache = args.dest / "jev.jsonl"
    have = _cached(run_cache, wanted)
    known = {}
    for cache in (args.source / "judge_inputs.jsonl", args.scout / "judge_inputs.jsonl", CACHE):
        known.update(_cached(cache, wanted.keys() - have.keys() - known.keys()))
    _write_rows(run_cache, [dict(key=k, answers=a) for k, a in known.items()], append=True)
    print(f"Imported the saved walks; {len(wanted) - len(have) - len(known)} standard rubric requests still needed.")


if __name__ == "__main__":
    main()
