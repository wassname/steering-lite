"""Fetch only projection dev artifacts from Modal into a private report directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import modal


MODEL_DIR = "Qwen--Qwen3.5-9B-g2351502a"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="directory of this private run")
    parser.add_argument("methods", nargs="+")
    parser.add_argument("--baseline", type=Path, required=True, help="local read-only model cache")
    parser.add_argument("--allow-running", action="store_true", help="retrieve recorded doses from a timed-out dev run")
    args = parser.parse_args()
    assert args.out.resolve() != args.baseline.parent.resolve()
    cache = modal.Volume.from_name("steering-lite-bsbench-v3")
    out = args.out / MODEL_DIR

    def fetch(rel):
        local = out / rel
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_suffix(local.suffix + ".tmp")
        with tmp.open("wb") as f:
            f.writelines(cache.read_file(f"bsbench/{MODEL_DIR}/{rel}"))
        tmp.replace(local)
        return local

    baselines = ("mean_diff", "random")
    for method in baselines:
        for rel in (f"walks/{method}_s0_full.json", f"answers/{method}_s0", f"answers_controls/{method}_s0"):
            source = args.baseline / rel
            if method == "random" and rel.startswith("answers_controls/"):
                continue
            path = out / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.is_symlink():
                assert source.exists(), source
                path.symlink_to(source.resolve(), target_is_directory=source.is_dir())
    for rel in ("answers/bare/bare.jsonl", "answers_controls/bare/bare.jsonl"):
        remote = fetch(rel)
        source = {row["scenario"]: (row["prompt"], row["text"]) for row in map(json.loads, (args.baseline / rel).open())}
        assert all((row["prompt"], row["text"]) == source[row["scenario"]] for row in map(json.loads, remote.open())), rel
    paths = []
    for method in args.methods:
        single_block = method.startswith("slow_mode-") or method == "mean_diff-direct-block16"
        assert single_block or method.startswith(("slow_proj-", "fast_proj-", "rand_proj-")), method
        cert = json.loads(fetch(f"walks/{method}_s0_dev.json").read_text())
        allowed = {"COMPLETE", "RUNNING"} if args.allow_running else {"COMPLETE"}
        assert cert["status"] in allowed and cert["method"] == method, cert["status"]
        expected_layers = [16] if single_block else list(range(6, 25))
        assert cert["layers"] == expected_layers, cert["layers"]
        paths.extend((f"vectors/{method}_s0.json", f"vectors/{method}_s0.safetensors", f"calib/{method}_s0.json"))
        for rungs in cert["sides"].values():
            for rung in rungs:
                paths.extend((rung["answers"], rung["control_answers"]))
        print(f"{method}\t{cert['timing']['total_s']:.1f}s\t{sum(map(len, cert['sides'].values()))} signed doses", flush=True)
    assert len(paths) == len(set(paths))
    with ThreadPoolExecutor(max_workers=10) as pool:
        for _ in pool.map(fetch, paths):
            pass


if __name__ == "__main__":
    main()
