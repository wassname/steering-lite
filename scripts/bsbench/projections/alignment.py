"""CPU-only alignment of the stored seed-0 BS-bench CAA with TICA writes. PI/gpt-6.2-sol."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from tabulate import tabulate

from steering_lite import Vector
from steering_lite.variants.rand_proj import random_rows
from steering_lite.variants.slow_proj import project, write_rows


def share(v, component):
    return float(component.double().square().sum() / v.double().square().sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vector", type=Path)
    parser.add_argument("basis", type=Path, nargs=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    vector = Vector.load(str(args.vector))
    assert vector.cfg.method == "mean_diff" and vector.cfg.seed == 0 and vector.cfg.normalize
    assert tuple(vector.cfg.layers) == tuple(range(6, 25))
    expected = {"model": "Qwen/Qwen3.5-9B", "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
                "hook": "block_output", "fit_lag": "8"}
    rows, files = [], {}
    for path in args.basis:
        with safe_open(path, framework="pt", device="cpu") as file:
            meta = file.metadata()
            assert expected.items() <= meta.items(), meta
            fit = meta["fit"]
            assert fit not in files, fit
            files[fit] = {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "metadata": meta}
            for layer in vector.cfg.layers:
                v = vector.stacked[layer]["v"][0].float()
                writes = write_rows(file, layer)
                assert writes.shape == (64, 4096) and v.shape == (4096,)
                covectors = file.get_tensor(f"layer_{layer:02d}.read_covectors")
                assert covectors.shape == writes.shape
                coordinates = (covectors.double() @ v.double()).tolist()
                rand = random_rows(layer, v.numel(), 64, vector.cfg.seed)
                for k in (16, 64):
                    slow = project(v, writes, k)
                    retained = share(v, slow)
                    assert abs(retained + share(v, v - slow) - 1) < 1e-6
                    rows.append(dict(fit=fit, block=layer, k=k, share=retained, chance=k / v.numel(),
                                     random_share=share(v, project(v, rand, k)), tica_coordinates=coordinates[:k]))
    assert set(files) == {"raw", "sibling_position_centered"}, files
    summary = []
    for fit in sorted(files):
        for k in (16, 64):
            subset = [row for row in rows if (row["fit"], row["k"]) == (fit, k)]
            summary.append({"fit": fit, "k": k, **{key: sum(r[key] for r in subset) / len(subset)
                            for key in ("share", "chance", "random_share")}})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "alignment.json").write_text(json.dumps({"vector": str(args.vector.resolve()),
        "vector_sha256": hashlib.sha256(args.vector.read_bytes()).hexdigest(), "bases": files,
        "summary": summary, "rows": rows}, indent=2) + "\n")
    for table in (summary, rows):
        print(tabulate([{key: f"{value:.3%}" if key in ("share", "chance", "random_share") else value
                        for key, value in row.items() if key != "tica_coordinates"} for row in table], headers="keys", tablefmt="github"))
        print()


if __name__ == "__main__":
    main()
