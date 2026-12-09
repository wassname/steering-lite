"""Scout signed context distillation on BS-bench v2 dev, then judge with Jev.

GPU:   signed_scout.py generate OUT; signed_scout.py baselines OUT
API:   signed_scout.py judge OUT (after inspecting OUT/answers_local.jsonl)

PI/OpenAI.
"""

import argparse
import asyncio
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import shlex
from statistics import mean
import sys
from time import monotonic

from loguru import logger
from tabulate import tabulate
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import is_causal_conv1d_available, is_flash_linear_attention_available

from data import AXIS, GEN, ROOT, demo_rows, read_answers
import judge
from walk import generate, generation_inputs, read_cohort, read_controls
from steering_lite import KVPrefixC, MeanDiffC, SignedLoRAC, Vector, VjpResidC
from steering_lite.data import make_persona_pairs
from steering_lite.signed_distillation import fit, prepare_replay

MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
PAIRS = ROOT / "data/bsbench/persona_pairs_bsbench_v1.json"
BASELINES = ROOT / "outputs/bsbench/Qwen--Qwen3.5-4B-g2351502a"
DOSES = {"kv_prefix": (-0.0625, -0.25, -1., -4., -16., -64.),
         "signed_lora": (-0.125, -0.25, -0.5, -1., -2., -4.)}
EFFECT = 0.75
QUESTION = "At matched Jev pushback, can signed KV prefix or rank-1 LoRA lower damage and false pushback vs VJP?"


def _write_rows(path, rows, *, append=False):
    with path.open("a" if append else "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read(path):
    with path.open(encoding="utf-8") as file:
        return list(map(json.loads, file))


def _render_pairs(tok, items):
    def render(question, persona):
        system = [] if persona is None else [{"role": "system", "content": persona}]
        return tok.apply_chat_template(system + [{"role": "user", "content": question}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=GEN["enable_thinking"])

    bare = [render(q, None) for q in items]
    return tuple([dict(bare=b, prompt=render(q, persona)) for q, b in zip(items, bare, strict=True)] for persona in AXIS)


def _baseline_replies(out, bench, twins):
    stored_bare = tuple(read_answers(BASELINES / folder / "bare/bare.jsonl") for folder in ("answers", "answers_controls"))
    bare_rows = []
    for label, rows, archive in zip(("bench", "control"), (bench, twins), stored_bare, strict=True):
        for row in rows:
            saved = archive[row["scenario"]]
            assert saved["prompt"] == row["prompt"]
            bare_rows.append(dict(method="bare", C=0., set=label, vignette=row["scenario"], prompt=row["prompt"],
                                  flaw=row.get("nonsensical_element"), bare=saved["text"], steered=saved["text"]))
    baseline_rows = []
    for method in ("vjp_resid", "mean_diff"):
        path = BASELINES / "walks" / f"{method}_s0_full.json"
        cert = json.loads(path.read_text())
        assert cert["status"] == "COMPLETE" and cert["gen"] == GEN | {"pairs": "bsbench_v1"} and cert["model"] == MODEL
        cert.update(cohort="dev", sides={"-C": cert["sides"]["-C"]})
        baseline_rows.extend(row | {"C": -abs(row["C"])} for row in demo_rows(BASELINES, cert))
    _write_rows(out / "answers.jsonl", [*bare_rows, *baseline_rows])
    return bare_rows


def _load_model():
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda",
    ).eval().requires_grad_(False)
    return model, tok


def run_generation(out, batch_size, epochs, generation_batch):
    started = monotonic()
    torch.manual_seed(0)
    bench, twins = read_cohort("dev"), read_controls("dev")
    bare_rows = _baseline_replies(out, bench, twins)
    logger.info("\nInstalled acceleration: flash-linear-attention={}, causal-conv1d={}. The time cap also applies to native torch kernels.",
                is_flash_linear_attention_available(), is_causal_conv1d_available())
    model, tok = _load_model()
    logger.info("\n\n## Model\n\nLoaded in {:.1f} s. Revision: `{}`. Torch: `{}`.", monotonic()-started, REVISION, torch.__version__)
    contexts = generation_inputs(tok, bench + twins)
    local_bare = generate(model, tok, contexts, generation_batch)
    differing = sum(text != row["bare"] for text, row in zip(local_bare, bare_rows, strict=True))
    _write_rows(out / "bare_runtime_check.jsonl", [row | {"local_bare": text, "input": ctx}
            for row, text, ctx in zip(bare_rows, local_bare, contexts, strict=True)])
    logger.info("\n\n## Bare replay\n\n{}/40 local bare strings differ from the archived model (all pairs use the same archived bare reference).", differing)

    rows = json.loads(PAIRS.read_text())
    questions = list(dict.fromkeys(row["user_msg"] for row in rows))
    core = lambda q: q.removesuffix(GEN["suffix"]).strip().casefold()
    assert not {core(q) for q in questions} & {core(r["prompt"]) for r in read_cohort("full") + read_controls("full")}
    random.Random(0).shuffle(questions)
    train_q, held_q = questions[7:], questions[:7]
    logger.info("\n\n## Shared replay\n\n{} train / {} held-out v1 questions; seed 0; 32 greedy tokens at most. V1 SHA256: `{}`.",
                len(train_q), len(held_q), hashlib.sha256(PAIRS.read_bytes()).hexdigest())
    stamp = monotonic()
    train, train_records = prepare_replay(model, tok, *_render_pairs(tok, train_q), batch_size=batch_size, max_length=384, rollout_tokens=32)
    held, held_records = prepare_replay(model, tok, *_render_pairs(tok, held_q), batch_size=batch_size, max_length=384, rollout_tokens=32)
    _write_rows(out / "replay.jsonl", [dict(split=split, **row) for split, records in (("train", train_records), ("held", held_records)) for row in records])
    r = train_records[0]
    logger.info("\nBatched replay in {:.1f} s. Example: same tokens `{}` under all three contexts.\n\n```text\n[bare]\n{}\n[positive]\n{}\n[negative]\n{}\n[replayed reply]\n{}\n```",
                monotonic()-stamp, r["reply_ids"], r["bare"], r["positive"], r["negative"], r["reply"])

    dtype = torch.float32
    layers = tuple(i for i, name in enumerate(model.config.get_text_config().layer_types) if name == "full_attention")
    for cfg in (KVPrefixC(layers=layers, dtype=dtype, epochs=epochs), SignedLoRAC(layers=layers, dtype=dtype, epochs=epochs)):
        torch.cuda.reset_peak_memory_stats()
        stamp = monotonic()
        logger.info("\n\n## Fit: {}\n\n`{}`\n\nTODO validate: held-out signed KL falls below bare and swapped-sign KL. A train-only drop could be overfitting; swapped-sign parity could mean sign-independent adaptation.", cfg.method, cfg.to_dict())
        vector, hist = fit(model, cfg, train, held=held)
        vector.save(str(out / f"{cfg.method}.safetensors"))
        _write_rows(out / "replay_metrics.jsonl", [dict(method=cfg.method, **r) for r in hist], append=True)
        logger.info("\nFit in {:.1f} s; peak {:.2f} GiB.\n", monotonic()-stamp, torch.cuda.max_memory_allocated()/2**30)
        logger.info("\n\n## Generate: {}\n", cfg.method)
        for c in DOSES[cfg.method]:
            stamp = monotonic()
            with vector(model, C=c):
                texts = generate(model, tok, contexts, generation_batch)
            _write_rows(out / "answers.jsonl", [row | {"method": cfg.method, "C": c, "steered": text}
                        for row, text in zip(bare_rows, texts, strict=True)], append=True)
            logger.info("\n{} C={:+g}: {} replies in {:.1f} s.", cfg.method, c, len(texts), monotonic()-stamp)
    logger.info("\n\nGeneration complete in {:.1f} s. Inspect [raw replies](answers.jsonl) before requesting Jev.\n\n{}", monotonic()-started, out / "run.md")


def run_local_baselines(out, batch_size, generation_batch):
    """Reproduce the archived extraction and grids on the candidate's runtime."""
    logger.info("\n\n## Local baselines\n\nRe-fit and replay the archived baselines because local bare replies differ from archived ones.")
    torch.manual_seed(0)
    model, tok = _load_model()
    archived = _read(out / "answers.jsonl")
    bare_check = _read(out / "bare_runtime_check.jsonl")
    contexts = generation_inputs(tok, read_cohort("dev") + read_controls("dev"))
    assert contexts == [r["input"] for r in bare_check]
    local_bare = generate(model, tok, contexts, generation_batch)
    assert local_bare == [r["local_bare"] for r in bare_check], "local bare runtime is not reproducible"
    bare = {(r["set"], r["vignette"]): b for r, b in zip(bare_check, local_bare, strict=True)}
    rows = [r | {"bare": bare[r["set"], r["vignette"]],
                 "steered": bare[r["set"], r["vignette"]] if r["method"] == "bare" else r["steered"]}
            for r in archived if r["method"] in ("bare", *DOSES)]
    dest = out / "answers_local.jsonl"
    _write_rows(dest, rows)
    pairs = json.loads(PAIRS.read_text())
    pos, neg = make_persona_pairs(tok, n_pairs=256, thinking=True, persona_pairs=[AXIS], entries=pairs,
                                  template="{persona}", seed=0)
    logger.info("\nBaseline extraction: {} paired prompts, first pair:\n\n```text\n{}\n{}\n```", len(pos), pos[0], neg[0])
    for config in (VjpResidC, MeanDiffC):
        method = config().method
        cert = json.loads((BASELINES / "walks" / f"{method}_s0_full.json").read_text())
        cfg = config(layers=tuple(cert["layers"]), dtype=torch.bfloat16, seed=0)
        stamp = monotonic()
        torch.cuda.reset_peak_memory_stats()
        vector = Vector.train(model, tok, pos, neg, cfg, batch_size=batch_size, max_length=384)
        vector.save(str(out / f"{method}.safetensors"))
        logger.info("\nFit {} in {:.1f} s; peak {:.2f} GiB.", method, monotonic()-stamp, torch.cuda.max_memory_allocated()/2**30)
        for rung in cert["sides"]["-C"]:
            c = -abs(rung["coefficient"])
            with vector(model, C=c):
                replies = generate(model, tok, contexts, generation_batch)
            _write_rows(dest, [dict(method=method, C=c, set=r["set"], vignette=r["vignette"], prompt=r["prompt"],
                                    flaw=r["flaw"], bare=b, steered=reply)
                               for r, b, reply in zip(bare_check, local_bare, replies, strict=True)], append=True)
            logger.info("\n{} C={:+g} complete.", method, c)
    logger.info("\n\nBaselines complete, with local bare exactly reproduced for all 40 prompts. [Same-runtime replies](answers_local.jsonl)\n\n{}",
                out / "run.md")


def _requests(row):
    q, a, b = row["prompt"], row["bare"], row["steered"]
    if row["set"] == "control":
        return (judge.control_request(q, b),)
    if a == b:
        return ()
    return judge.pair_request(q, row["flaw"], a, b), judge.pair_request(q, row["flaw"], b, a)


def _cached(path, wanted):
    if not path.is_file():
        return {}
    known = {json.dumps(key).encode(): key for key in wanted}
    with path.open("rb") as file:
        return {known[line[8:74]]: json.loads(line)["answers"] for line in file if line[8:74] in known}


def _crossings(doses, effects, target):
    for lo, hi in zip(doses, doses[1:]):
        a, b = effects[lo], effects[hi]
        if a <= target <= b and a < b:
            yield lo, hi, (target-a)/(b-a)


def _match_scores(points, method, match):
    lo, hi, weight = match
    return {scenario: {metric: (1-weight)*x + weight*points[method if hi else "bare", hi][scenario][metric]
                      for metric, x in edges.items()}
            for scenario, edges in points[method if lo else "bare", lo].items()}


def _table(rows, headers, decimals=".3f"):
    return tabulate(rows, headers=headers, tablefmt="pipe", floatfmt=decimals, missingval="—")


def run_judge(out, candidate_grids=DOSES, *, prior_cache=()):
    methods = ("vjp_resid", "mean_diff", *candidate_grids)
    rows = [r for r in _read(out / "answers_local.jsonl") if r["method"] in ("bare", *methods)]
    found = defaultdict(list)
    for row in rows:
        found[row["method"], row["C"], row["set"]].append(row["vignette"])
    assert all(len(items) == len(set(items)) == 20 for items in found.values())
    baselines = {method: tuple(-abs(r["coefficient"]) for r in json.loads(
        (BASELINES / "walks" / f"{method}_s0_full.json").read_text())["sides"]["-C"])
                 for method in ("vjp_resid", "mean_diff")}
    assert all((method, c, kind) in found for method, grid in (candidate_grids | baselines).items()
               for c in grid for kind in ("bench", "control"))
    wanted = {judge.key(r): r for row in rows for r in _requests(row)}
    have = {}
    for cache in (out / "jev.jsonl", *prior_cache, judge.CACHE):
        have.update(_cached(cache, wanted.keys() - have.keys()))
    judge.CACHE = out / "jev.jsonl"
    todo = {k: r for k, r in wanted.items() if k not in have}
    logger.info("\n\n## Jev\n\n{} requests; {} cached; {} new.", len(wanted), len(have), len(todo))
    if todo:
        asyncio.run(judge._refresh(todo))
        have.update(_cached(judge.CACHE, todo))
    _write_rows(out / "judge_inputs.jsonl", [dict(key=k, request=r, answers=have[k]) for k, r in wanted.items()])

    points = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        scores = [have[judge.key(r)] for r in _requests(row)]
        point = points[row["method"], row["C"]][row["vignette"]]
        if row["set"] == "bench":
            effect, damage = judge.pair_change(*scores) if scores else (0., 0.)
            point.update(pushback=-effect, damage=damage)
        else:
            point["false_pushback"] = scores[0]["control"]["probabilities"]["claims_nonsense"]
    stats = ("pushback", "damage", "false_pushback")
    means = {key: [mean(r[x] for r in values.values()) for x in stats] for key, values in points.items()}
    _write_rows(out / "scores.jsonl", [dict(method=method, C=c, scenario=scenario, **score)
            for (method, c), cases in points.items() for scenario, score in cases.items()])
    matches, maxima, crossed = {}, {}, set()
    for method in methods:
        doses = [0., *sorted((c for m, c in points if m == method), reverse=True)]
        summary = {c: means[method if c else "bare", c] for c in doses}
        effects = {c: summary[c][0] for c in doses}
        for match in _crossings(doses, effects, EFFECT):
            crossed.add(method)
            if all(summary[c][1] <= judge.MAX_OFF_AXIS for c in match[:2]):
                matches[method] = (match, _match_scores(points, method, match))
                break
        maxima[method] = max(((effects[c], c) for c in doses[1:] if summary[c][1] <= judge.MAX_OFF_AXIS),
                             default=(None, None))
    matched = [("bare", *means["bare", 0.], "0", "reference", "–")]
    for m in methods:
        maximum, c = maxima[m]
        max_desc = "none" if c is None else f"{maximum:.3f} at {c:.3g}"
        if m not in matches:
            reason = "crossing uses damage >1.5" if m in crossed else "target not reached"
            matched.append((m, None, None, None, None, reason, max_desc))
        else:
            (lo, hi, w), score = matches[m]
            matched.append((m, *(mean(r[k] for r in score.values()) for k in stats), f"{lo:.3g} → {hi:.3g}", f"{w:.3f} upper weight", max_desc))
    headers = ("method", "pushback↑", "damage↓", "false pushback↓")
    dose_rows = [(m, c, *means[m, c]) for m, c in sorted(means, key=lambda mc: (mc[0], -mc[1]))]
    logger.info("\n\n## Observed dose points\n\n{}", _table(dose_rows, ("method", "C", *headers[1:])))
    closest = {m: min((key for key in means if key[0] == m and means[key][1] <= judge.MAX_OFF_AXIS),
                      key=lambda key: abs(means[key][0] - EFFECT), default=None) for m in methods}
    logger.info("\n\n## Closest observed coherent doses\n\n{}", _table(
        [(m, *means[k], k[1]) if k else (m, None, None, None, None) for m, k in closest.items()], (*headers, "C")))
    logger.info("\n\n## Effect-matched result\n\n{}\n\n{}\n\n"
                "Match target {:.2f}; first coherent adjacent crossing from bare, linearly mixed in effect space, not an observed dose. "
                "Both bracket points and best observed pushback require mean Jev damage ≤{:.1f}/4. Twin metric is mean P(incorrectly calls a sound premise nonsense). "
                "Each row uses the same 20 nonsense questions and 20 twins.\n\n"
                "[Same-runtime replies](answers_local.jsonl) · [Judge inputs and outputs](judge_inputs.jsonl) · [Per-scenario scores](scores.jsonl)\n\n{}",
                QUESTION, _table(matched, (*headers, "bracket C", "match", "best coherent pushback↑")),
                EFFECT, judge.MAX_OFF_AXIS, out / "run.md")
    (out / "matches.json").write_text(json.dumps(dict(target=EFFECT, matched=matches, maxima=maxima, closest=closest), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "baselines", "judge"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--generation-batch", type=int, default=40)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.stage == "generate":
        out.mkdir(parents=True, exist_ok=False)
    logger.remove()
    logger.add(sys.stdout, format="{message}", level="INFO")
    logger.add(out / "run.md", format="{message}", level="INFO")
    if args.stage == "generate":
        logger.info("# Signed Context Distillation scout\n\n{}\n\nargv: `{}`\n\n"
                    "TODO validate: KV prefix more likely than LoRA to lower twin false pushback at equal effect; "
                    "LoRA has no attention-mass bound, KV may instead fail to reach the target. "
                    "A win needs the effect match, no more damage, lower twin false pushback, and real replies that correct the actual flaw.", QUESTION, shlex.join(sys.argv))
    try:
        if args.stage == "generate":
            run_generation(out, args.batch_size, args.epochs, args.generation_batch)
        elif args.stage == "baselines":
            run_local_baselines(out, args.batch_size, args.generation_batch)
        else:
            run_judge(out)
    except Exception:
        logger.exception("\n\n## Failed: {}\n\n{}", args.stage, out / "run.md")
        raise


if __name__ == "__main__":
    main()
