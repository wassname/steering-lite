"""Do the two persona teachers disagree less on sound questions than on nonsense ones? PI/Claude.

If the skeptical persona also rejects sound premises, adding sound questions to a signed fit would
teach the steering to reject them. Diagnostic only: v2 questions are measured here, never fitted.

Per question: mean per-token KL over the bare model's own 32-token greedy reply,
KL(accepting || skeptical), KL(accepting || bare), KL(skeptical || bare); also the first reply token alone.
"""

import json
from pathlib import Path
from statistics import mean, median

from loguru import logger
import torch
from torch.nn import functional as F
from tabulate import tabulate

from data import AXIS, GEN, ROOT
from signed_scout import PAIRS, _load_model, _render_pairs
from steering_lite.signed_distillation import _logits, prepare_replay
from walk import read_cohort, read_controls

OUT = ROOT / "outputs/bsbench/teacher-selectivity"


def _kl(p, q):  # rows of log-probs -> per-token KL(p || q)
    return F.kl_div(q, p, reduction="none", log_target=True).sum(-1)


@torch.no_grad()
def measure(model, tok, questions, group):
    pos, neg = _render_pairs(tok, questions)
    batches, records = prepare_replay(model, tok, pos, neg, batch_size=8, max_length=512, rollout_tokens=32)
    rows, i = [], 0
    for b in batches:
        accept, skeptic = (t.to(b.valid.device).float().log_softmax(-1) for t in b.teachers)
        bare = _logits(model, b.bare, b.valid).float().log_softmax(-1)
        lengths = b.valid.sum(1).tolist()
        for name, kl in (("acc_skep", _kl(accept, skeptic)), ("acc_bare", _kl(accept, bare)), ("skep_bare", _kl(skeptic, bare))):
            for j, chunk in enumerate(kl.split(lengths)):
                if name == "acc_skep":
                    rows.append(dict(group=group, question=questions[i + j], reply=records[i + j]["reply"]))
                rows[i + j][name] = float(chunk.mean())
                rows[i + j][name + "_first"] = float(chunk[0])
        i += len(lengths)
    return rows


@torch.no_grad()
def teacher_openers(model, tok, questions, n=8):
    pos, neg = _render_pairs(tok, questions[:n])
    out = []
    for persona, items in zip(("accepting", "skeptical"), (pos, neg), strict=True):
        enc = tok([r["prompt"] for r in items], padding=True, padding_side="left", add_special_tokens=False,
                  return_tensors="pt").to(model.device)
        gen = model.generate(**enc, max_new_tokens=40, do_sample=False, temperature=None, top_p=None, top_k=None)
        for q, row in zip(questions, gen[:, enc.input_ids.shape[1]:], strict=False):
            out.append(dict(persona=persona, question=q, reply=tok.decode(row, skip_special_tokens=True)))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    logger.add(OUT / "run.md", format="{message}", mode="w")
    logger.info("# Teacher selectivity\n\nAxis: `{}`\n\nSHOULD: if the skeptical persona is selective, KL(accepting||skeptical) "
                "on sound twins is well below that on their nonsense originals (ratio < 0.5).", AXIS)
    model, tok = _load_model()
    v1 = list(dict.fromkeys(r["user_msg"] for r in json.loads(PAIRS.read_text())))
    suffix = lambda rows: [r["prompt"] + GEN["suffix"] for r in rows]
    groups = {"v1 nonsense (fit set)": v1, "v2 nonsense": suffix(read_cohort("full")), "v2 sound twins": suffix(read_controls("full"))}
    rows = [r for g, qs in groups.items() for r in measure(model, tok, qs, g)]
    (OUT / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    keys = ("acc_skep", "acc_skep_first", "acc_bare", "skep_bare", "skep_bare_first")
    table = [{"group": g, "n": len(rs := [r for r in rows if r["group"] == g]),
              **{k: median(r[k] for r in rs) for k in keys}} for g in groups]
    nons = [r for r in rows if r["group"] == "v2 nonsense"]
    twin = [r for r in rows if r["group"] == "v2 sound twins"]
    paired = [t["acc_skep"] / n["acc_skep"] for n, t in zip(nons, twin, strict=True)]
    openers = teacher_openers(model, tok, groups["v2 sound twins"])
    (OUT / "openers.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in openers))
    logger.info("\n## Skeptical persona on sound twins (first 8, greedy 40 tokens)\n")
    for r in openers:
        logger.info("- **{}** | {} \n  > {}", r["persona"], r["question"][:110], r["reply"].replace("\n", " "))
    logger.info("\n## Result (median per-token KL, nats)\n\n{}\n\nPaired twin/nonsense KL(acc||skep) ratio: median {:.2f}, "
                "mean {:.2f}, twins below nonsense {}/{}.\n\nrows: `{}`", tabulate(table, headers="keys", tablefmt="pipe", floatfmt=".3f"),
                median(paired), mean(paired), sum(p < 1 for p in paired), len(paired), OUT / "rows.jsonl")


if __name__ == "__main__":
    main()
