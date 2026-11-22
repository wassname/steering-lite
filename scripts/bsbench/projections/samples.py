"""Write three fixed-order full dev answers per projection at scored doses."""
import argparse
import json
from pathlib import Path
import random


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_dir", type=Path)
    p.add_argument("scores", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = json.loads(args.scores.read_text())
    def records(path):
        with path.open() as f:
            rows = [json.loads(line) for line in f]
        return {row["scenario"]: row for row in rows}

    bare = records(args.model_dir / "answers/bare/bare.jsonl")
    ids = sorted({r["vignette"] for r in data["rows"]})
    picks = random.Random(20261122).sample(ids, 3)
    lines = ["# Full steered answers", "", "The same three dev questions for every variant: seed 20261122, two +C then one −C. Each sign uses its best scored dose; if none is admissible, it uses the scored dose with least other change."]
    for method in data["scores"]:
        name = method["method"]
        if "_proj-" not in name:
            continue
        cert = json.loads((args.model_dir / f"walks/{name}_s0_dev.json").read_text())
        lines += ["", f"## {name}"]
        for i, (side, vignette) in enumerate(zip(("+C", "+C", "-C"), picks, strict=True), start=1):
            best = method["best"][side] or min((r for r in method["means"] if r["side"] == side), key=lambda r: r["other"])
            dose = next(r for r in cert["sides"][side] if r["coefficient"] == best["C"])
            answer = records(args.model_dir / dose["answers"])[vignette]
            assert answer["prompt"] == bare[vignette]["prompt"]
            lines += ["", f"### {i}. {vignette}, {side}, RMS KL {dose['kl_rms']:.3g}", "", "Question:", "", answer["prompt"], "",
                      "Bare:", "", bare[vignette]["text"], "", "Steered:", "", answer["text"], ""]
    args.out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
