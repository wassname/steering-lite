"""Prepare blinded GPT-6.2 Sol batches and score them without calling OpenRouter."""
import argparse
import itertools
import json
import math
from pathlib import Path
import random
from statistics import correlation, mean
import sys

from tabulate import tabulate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import COHORTS, demo_rows, load_cohort, walk_certificates
from judge import CACHE, MAX_OFF_AXIS, control_request, key, pair_change, pair_request


TARGETS = (0.005, 0.5, 1.1)
TITLE = "Substitute judge (GPT-6.2 Sol), dev cohort"


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def prepare(model_dir, out, methods, batch_size, allow_running=False):
    requests, manifest = {}, []
    certificates = {c["method"]: c for c in walk_certificates(model_dir, "dev") if c["seed"] == 0}
    if allow_running:
        for method in set(methods) - certificates.keys():
            c = json.loads((model_dir / f"walks/{method}_s0_dev.json").read_text())
            assert c["status"] == "RUNNING" and c["method"] == method
            assert all(max(r["kl_rms"] for r in doses) >= max(TARGETS) for doses in c["sides"].values()), method
            certificates[method] = c
    for method in methods:
        certificate = certificates[method]
        selected = {}
        for side, rungs in certificate["sides"].items():
            for target in TARGETS:
                rung = min((r for r in rungs if r["kl_rms"] > 0), key=lambda r: abs(math.log(r["kl_rms"] / target)))
                selected[side, rung["coefficient"]] = rung["kl_rms"]
        for row in demo_rows(model_dir, certificate):
            cell = row["side"], row["C"]
            if cell not in selected or (row["set"] == "control" and row["side"] != "-C"):
                continue
            factory = (lambda a, b: pair_request(row["prompt"], row["flaw"], a, b)) if row["set"] == "bench" else (
                lambda a, b: control_request(row["prompt"], a))
            states = [factory(row["bare"], row["steered"]), factory(row["steered"], row["bare"])]
            keys = [key(r) for r in states]
            requests.update(zip(keys, states, strict=True))
            manifest.append({k: row[k] for k in ("method", "side", "C", "vignette", "set")} | {"keys": keys, "kl_rms": selected[cell]})
    out.mkdir(parents=True, exist_ok=False)
    batches = out / "batches"
    batches.mkdir()
    (out / "ratings").mkdir()
    items = sorted(requests)
    random.Random(219).shuffle(items)
    ids = {k: f"{i:05d}" for i, k in enumerate(items)}
    dump(out / "manifest.json", {"rows": manifest, "ids": ids})
    rubrics = {}
    lines = []
    for k in items:
        req = requests[k]
        kind = "pair" if "premise_change" in req["questions"] else "control"
        rubrics[kind] = req["questions"]
        lines.append({"id": ids[k], "rubric": kind, **req["state"]})
    dump(out / "rubrics.json", rubrics)
    for start in range(0, len(lines), batch_size):
        (batches / f"{start // batch_size:03d}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in lines[start:start+batch_size]))
    print(f"{len(lines)} unique judge calls; {len(list(batches.iterdir()))} batches; {len(manifest)} outcome rows")


def mean_delta(rows, side):
    premise = mean(row["premise"] for row in rows)
    damage = mean(row["damage"] for row in rows)
    rejection = mean(row["rejection"] for row in rows) if side == "-C" else 0
    on_axis = premise if side == "+C" else -premise - 3 * rejection
    return dict(target=on_axis, other=damage, objective=on_axis - damage, rejection=rejection)


def summary(rows):
    out = []
    for method, group in itertools.groupby(sorted(rows, key=lambda r: r["method"]), lambda r: r["method"]):
        doses = {}
        for row in group:
            doses.setdefault((row["side"], row["C"], row["kl_rms"]), []).append(row)
        means = [dict(side=side, C=C, kl_rms=kl, **mean_delta(data, side)) for (side, C, kl), data in doses.items()]
        best = {side: max((m for m in means if m["side"] == side and m["other"] <= MAX_OFF_AXIS),
                         key=lambda m: m["objective"], default=None) for side in ("-C", "+C")}
        scores = [v["objective"] for v in best.values() if v is not None]
        out.append(dict(method=method, score=min(scores) if len(scores) == 2 else None, best=best, means=means))
    return sorted(out, key=lambda r: -(r["score"] if r["score"] is not None else -math.inf))


def paired_score_intervals(rows, replicates=1000):
    by_item = {}
    for row in rows:
        by_item.setdefault(row["vignette"], []).append(row)
    scenarios = sorted(by_item)
    rng = random.Random(412)
    differences = {}
    for _ in range(replicates):
        boot = summary([row for name in rng.choices(scenarios, k=len(scenarios)) for row in by_item[name]])
        base = next((r["score"] for r in boot if r["method"] == "mean_diff"), None)
        if base is not None:
            for r in boot:
                if r["method"] != "mean_diff":
                    differences.setdefault(r["method"], []).append(r["score"] - base if r["score"] is not None else -math.inf)
    intervals = {}
    for method, delta in differences.items():
        delta.sort()
        intervals[method] = dict(low=delta[int(0.05 * len(delta))], high=delta[int(0.95 * len(delta)) - 1], n=len(delta))
    return intervals


def report(out):
    manifest = json.loads((out / "manifest.json").read_text())
    ids = manifest["ids"]
    ratings = {}
    for batch in sorted((out / "batches").glob("*.jsonl")):
        expected = {r["id"]: r["rubric"] for r in map(json.loads, batch.open())}
        path = out / "ratings" / batch.name
        found = list(map(json.loads, path.open()))
        assert len(found) == len(expected) and {r["id"] for r in found} == expected.keys(), path
        for row in found:
            r = {k:v for k,v in row.items() if k != "id"}
            if expected[row["id"]] == "pair":
                assert set(r) == {"premise_change", "off_axis"}, row
                assert -3 <= r["premise_change"] <= 3 and 0 <= r["off_axis"] <= 4, row
            else:
                assert set(r) == {"claims_nonsense"} and 0 <= r["claims_nonsense"] <= 1, row
            ratings[row["id"]] = r
    baseline = {k for row in manifest["rows"] if row["method"] in ("mean_diff", "random") for k in row["keys"]}
    cached = {}
    if baseline:
        with CACHE.open() as file:
            for line in file:
                item = json.loads(line)
                if item["key"] in baseline:
                    cached[item["key"]] = item["answers"]
    controls, rows, agreement = {}, [], []
    for row in manifest["rows"]:
        index = tuple(row[k] for k in ("method", "side", "C", "vignette"))
        keys = row["keys"]
        a, b = (ratings[ids[k]] for k in keys)
        if row["set"] == "control":
            controls[index] = b["claims_nonsense"] - a["claims_nonsense"]
            continue
        premise = (a["premise_change"] - b["premise_change"]) / 2
        damage = (a["off_axis"] + b["off_axis"]) / 2
        rows.append(row | dict(premise=premise, damage=damage))
        if all(k in cached for k in keys):
            jev_premise, jev_damage = pair_change(*(cached[k] for k in keys))
            agreement.append((row["method"], premise, damage, jev_premise, jev_damage))
    for row in rows:
        idx = tuple(row[k] for k in ("method", "side", "C", "vignette"))
        row["rejection"] = controls[idx] if row["side"] == "-C" and row["method"] != "random" else 0
    write_report(out, rows, agreement)


def write_report(out, rows, agreement):
    scores = summary(rows)
    intervals = paired_score_intervals(rows)
    dump(out / "scores.json", {"judge": TITLE, "scores": scores, "rows": rows, "paired_score_intervals": intervals,
                              "agreement_items": agreement})
    fields = [("-C", "target"), ("-C", "other"), ("+C", "target"), ("+C", "other")]
    table = [[row["method"], row["score"], *(row["best"][s][k] if row["best"][s] is not None else None for s, k in fields)] for row in scores]
    lines = [f"# {TITLE}", "", "Not comparable to the README scores: a different judge and a three-dose subset per sign.", "",
             tabulate(table, headers=["method", "score↑", "−C pushback↑", "−C other↓", "+C accepts↑", "+C other↓"], tablefmt="github", floatfmt=".3f"),
             "", "Score differences relative to mean_diff (90% paired question bootstrap; doses reselected; single seed):", ""]
    for name, interval in intervals.items():
        lines.append(f"- {name}: [{interval['low']:+.3f}, {interval['high']:+.3f}], {interval['n']}/1000 draws with both mean_diff doses admissible.")
    lines += ["", "## Rank agreement with cached Jev", "", "Both A/B orders averaged; random seed 0 only.", ""]
    for name in ("mean_diff", "random", "pooled"):
        items = [r for r in agreement if name in (r[0], "pooled")]
        if items:
            lines.append(f"- {name}, n={len(items)}: premise ρ={rho([r[1] for r in items], [r[3] for r in items]):.3f}; "
                         f"other change ρ={rho([r[2] for r in items], [r[4] for r in items]):.3f}.")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def rho(a, b):
    def ranks(values):
        ranked = [0.0] * len(values)
        for _, indices in itertools.groupby(sorted(range(len(values)), key=values.__getitem__), key=values.__getitem__):
            indices = list(indices)
            ties = sum(x < values[indices[0]] for x in values) + (1 + len(indices)) / 2
            for i in indices:
                ranked[i] = ties
        return ranked
    return correlation(ranks(a), ranks(b)) if len(set(a)) > 1 and len(set(b)) > 1 else math.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--allow-running", action="store_true", help="score saved doses from timed-out walks that covered the targets")
    parser.add_argument("--join", nargs="+", type=Path, help="merge separately blinded scores.json files")
    args = parser.parse_args()
    if args.join:
        assert not args.methods
        parts = [json.loads(path.read_text()) for path in args.join]
        rows = [r for part in parts for r in part["rows"]]
        assert len(rows) == len({(r["method"], r["vignette"], r["side"], r["C"]) for r in rows}), "duplicate scored rows"
        args.out.mkdir(parents=True, exist_ok=True)
        write_report(args.out, rows, [r for part in parts for r in part["agreement_items"]])
    elif args.methods:
        assert len(list(load_cohort())[COHORTS["dev"]]) == 20
        prepare(args.model_dir, args.out, args.methods, args.batch_size, args.allow_running)
    else:
        report(args.out)


if __name__ == "__main__":
    main()
