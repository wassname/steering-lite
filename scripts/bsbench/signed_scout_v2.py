"""Replay calibrated prefix and separable middle-layer LoRA on BS-bench dev. PI/OpenAI."""

import argparse
from collections import defaultdict
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import random
import shlex
from statistics import mean
import sys
from time import monotonic

from loguru import logger
import torch
from torch.nn import functional as F

from signed_scout import (
    DOSES, EFFECT, GEN, PAIRS, QUESTION, ROOT, _load_model, _read, _render_pairs, _table, _write_rows,
    generate, generation_inputs, read_cohort, read_controls, run_judge,
)
from steering_lite import KVPrefixC, SignedLoRAC, Vector
from steering_lite.signed_distillation import _logits, fit, prepare_replay
from steering_lite.variants.kv_prefix import prefix_mass

V1 = ROOT / "outputs/bsbench/signed-distill-scout-v1"
SOUND = ROOT / "data/bsbench/sound_train_v1.jsonl"
MIDDLE = (7, 11, 15, 19, 23)
CANDIDATES = ("kv_prefix_cal", "signed_lora_mid", "signed_lora_mid_sound")
TOLERANCE = 0.05


def _parity(model, tok, batch_size):
    source = _read(V1 / "answers_local.jsonl")
    check = _read(V1 / "bare_runtime_check.jsonl")
    contexts = generation_inputs(tok, read_cohort("dev") + read_controls("dev"))
    bare_rows = [r for r in source if r["method"] == "bare"]
    assert len(bare_rows) == len(check) == len(contexts) == 40
    assert contexts == [r["input"] for r in check]
    bare = generate(model, tok, contexts, batch_size)
    assert bare == [r["local_bare"] for r in check] == [r["bare"] for r in bare_rows], "local bare parity failed"
    assert all(r["bare"] == r["steered"] for r in bare_rows)
    logger.info("\n\n## Bare parity\n\n40/40 exact against `{}`. Reusing the saved all-layer adapters and residual baselines from that file.",
                V1 / "answers_local.jsonl")
    return source, bare_rows, contexts


def _replay(model, tok, out, batch_size):
    entries = json.loads(PAIRS.read_text())
    questions = list(dict.fromkeys(r["user_msg"] for r in entries))
    random.Random(0).shuffle(questions)
    held_q, train_q = questions[:7], questions[7:]
    v1_sources = {r["source"]: r["user_msg"] for r in entries}
    sound_rows = _read(SOUND)
    assert len(sound_rows) == len({r["v1_source"] for r in sound_rows}) == 12
    assert all(v1_sources[r["v1_source"]] in train_q for r in sound_rows)
    sound = [r["prompt"] for r in sound_rows]
    norm = lambda text: " ".join(text.removesuffix(GEN["suffix"]).casefold().split())
    test = [r["prompt"] for r in read_cohort("full") + read_controls("full")]
    assert len({norm(q) for q in sound}) == len(sound)
    assert not {norm(q) for q in sound + questions} & {norm(q) for q in test}
    nearest = [max((SequenceMatcher(None, norm(q), norm(held)).ratio(), held) for held in test) for q in sound]
    assert max(s for s, _ in nearest) < 0.70
    _write_rows(out / "sound_overlap_check.jsonl", [r | {"nearest_ratio": s, "nearest_v2": q}
                for r, (s, q) in zip(sound_rows, nearest, strict=True)])

    kwargs = dict(batch_size=batch_size, max_length=384, rollout_tokens=32)
    train, train_records = prepare_replay(model, tok, *_render_pairs(tok, train_q), **kwargs)
    held, held_records = prepare_replay(model, tok, *_render_pairs(tok, held_q), **kwargs)
    records = [dict(split=split, **r) for split, rows in (("train", train_records), ("held", held_records)) for r in rows]
    assert records == _read(V1 / "replay.jsonl"), "v1 replay or teacher format changed"
    rendered = generation_inputs(tok, [{"prompt": q} for q in sound])
    targets = [dict(bare=q, prompt=q) for q in rendered]
    anchors, sound_records = prepare_replay(model, tok, targets, targets, bare_targets=True, **kwargs)
    _write_rows(out / "replay.jsonl", records + [dict(split="sound", **r, **s) for r, s in zip(sound_records, sound_rows, strict=True)])
    digest = hashlib.sha256(SOUND.read_bytes()).hexdigest()
    logger.info("\n\n## Training replay\n\n55/55 rendered persona contexts and bare reply token sequences exactly reproduced. "
                "The sound variant alone adds 12 train-only sound repairs with the unsteered distribution as both targets, SHA256 `{}`. "
                "Max lexical similarity to a v2 prompt or twin: {:.3f}. Example:\n\n```text\n{}\n{}\n```",
                digest, max(s for s, _ in nearest), sound_records[0]["bare"], sound_records[0]["reply"])
    return train, held, anchors


@torch.no_grad()
def _rms_kl(model, vector, held, bare, dose):
    with vector(model, C=dose):
        entries = [F.kl_div(_logits(model, b.bare, b.valid).float().log_softmax(-1), a,
                            reduction="none", log_target=True).sum(-1)
                   for b, a in zip(held, bare, strict=True)]
    return float(torch.cat(entries).square().mean().sqrt())


def _reference_kl(model, held):
    with torch.no_grad():
        bare = [_logits(model, b.bare, b.valid).float().log_softmax(-1) for b in held]
    lo, hi, weight = json.loads((V1 / "matches.json").read_text())["matched"]["vjp_resid"][0]
    vjp = Vector.load(str(V1 / "vjp_resid.safetensors"))
    a, b = (_rms_kl(model, vjp, held, bare, c) for c in (lo, hi))
    nominal = (1 - weight) * a + weight * b
    logger.info("\n\n## Dose locator\n\nVJP's +0.75 Jev bracket has held-v1 bare-to-steered RMS KL {:.3f}–{:.3f} nats; "
                "use {:.3f} only to center the grid, not to match effects.", a, b, nominal)
    return bare, nominal


def _grid(model, vector, held, bare, nominal, name, out):
    coarse = range(-6, 11) if name == "kv_prefix_cal" else range(-5, 3)
    probe = {step: _rms_kl(model, vector, held, bare, -2.**step) for step in coarse}
    center = min(coarse, key=lambda step: abs(probe[step] - nominal))
    fine = range(max(3 * min(coarse), 3 * center - 4), min(3 * max(coarse), 3 * center + 4) + 1)
    grid = sorted({-2.**(i/3) for i in fine} | {-2.**i for i in (min(coarse), max(coarse))}, reverse=True)
    _write_rows(out / "kl_probes.jsonl", [dict(method=name, C=-2.**e, rms_kl=v, selected_center=e == center)
                for e, v in probe.items()], append=True)
    logger.info("\n{}: RMS KL at grid center {:.3f}; C grid `{}`.", name, probe[center], grid)
    return grid


def _generate_doses(model, tok, vector, name, grid, out, bare_rows, contexts, batch_size):
    for c in grid:
        stamp = monotonic()
        with vector(model, C=c):
            texts = generate(model, tok, contexts, batch_size)
        _write_rows(out / "answers_local.jsonl", [row | {"method": name, "C": c, "steered": t}
                    for row, t in zip(bare_rows, texts, strict=True)], append=True)
        logger.info("{} C={:+.6g}: 40 replies in {:.1f} s.", name, c, monotonic()-stamp)


def _train_and_generate(out, args):
    torch.manual_seed(0)
    model, tok = _load_model()
    source, bare_rows, contexts = _parity(model, tok, args.generation_batch)
    _write_rows(out / "answers_local.jsonl", source)
    train, held, anchors = _replay(model, tok, out, args.batch_size)
    bare, nominal = _reference_kl(model, held)
    all_attn = tuple(i for i, name in enumerate(model.config.get_text_config().layer_types) if name == "full_attention")
    prefix = KVPrefixC(layers=all_attn, dtype=torch.float32, epochs=args.prefix_epochs, target_mass=0.075)
    lora = SignedLoRAC(layers=MIDDLE, dtype=torch.float32)
    grids = dict(DOSES)
    for name, cfg in zip(CANDIDATES, (prefix, lora, lora), strict=True):
        stamp = monotonic()
        torch.cuda.reset_peak_memory_stats()
        logger.info("\n\n## Fit: {}\n\n`{}`\n\nTODO validate: held signed KL below bare and swapped.", name, cfg.to_dict())
        vector, history = fit(model, cfg, train, held=held, initial_layers=all_attn if cfg is lora else None,
                              anchors=anchors if name == "signed_lora_mid_sound" else ())
        vector.save(str(out / f"{name}.safetensors"))
        _write_rows(out / "replay_metrics.jsonl", [dict(method=name, **r) for r in history], append=True)
        logger.info("\nFit in {:.1f} s; peak {:.2f} GiB.", monotonic()-stamp, torch.cuda.max_memory_allocated()/2**30)
        if cfg is prefix:
            mass = [dict(split=split, C=c, **row) for split, b in (("train", train), ("held", held))
                    for c in (1., -1.) for row in prefix_mass(model, vector, b, C=c)]
            _write_rows(out / "prefix_mass.jsonl", mass)
            logger.info("\nPost-fit per-layer median KV mass (held v1, -C):\n\n{}", _table(
                [(r["layer"], r["start"], r["stop"], r["median"]) for r in mass if r["split"] == "held" and r["C"] == -1.],
                ("layer", "reply start", "reply stop", "median virtual mass")))
        grids[name] = _grid(model, vector, held, bare, nominal, name, out)
        _generate_doses(model, tok, vector, name, grids[name], out, bare_rows, contexts, args.generation_batch)
        (out / "grids.json").write_text(json.dumps(grids, indent=2) + "\n")
    logger.info("\nAll candidates generated. Read [actual replies](answers_local.jsonl) before Jev.\n\n{}", out / "run.md")


def _refine(out, args):
    report = json.loads((out / "matches.json").read_text())
    grids = json.loads((out / "grids.json").read_text())
    grouped = defaultdict(list)
    for row in _read(out / "scores.jsonl"):
        grouped[row["method"], row["C"]].append(row["pushback"])
    baseline_methods = ("vjp_resid", "mean_diff")
    shortlist = {}
    for m in (*baseline_methods, *CANDIDATES):
        closest = report["closest"][m]
        if closest is not None and abs(mean(grouped[tuple(closest)]) - EFFECT) <= TOLERANCE:
            continue
        if m not in report["matched"]:
            continue
        lo, hi, w = report["matched"][m][0]
        if lo:
            c = -abs(lo)**(1-w) * abs(hi)**w
        else:
            c = hi * w
        assert (m, c) not in grouped
        shortlist[m] = c
    logger.info("\n\n## Generate one Jev-guided intermediate dose per unresolved bracket\n\n`{}`", shortlist)
    if not shortlist:
        return
    model, tok = _load_model()
    _, bare_rows, contexts = _parity(model, tok, args.generation_batch)
    for m, c in shortlist.items():
        vector = Vector.load(str((V1 if m in baseline_methods else out) / f"{m}.safetensors"))
        _generate_doses(model, tok, vector, m, [c], out, bare_rows, contexts, args.generation_batch)
        if m in grids:
            grids[m].append(c)
    (out / "grids.json").write_text(json.dumps(grids, indent=2) + "\n")
    logger.info("\nInspect the appended replies before rescoring.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "judge", "refine"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--prefix-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--generation-batch", type=int, default=40)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.stage == "generate":
        out.mkdir(parents=True, exist_ok=False)
    logger.remove()
    logger.add(sys.stdout, format="{message}")
    logger.add(out / "run.md", format="{message}")
    try:
        if args.stage == "generate":
            logger.info("# Signed context distillation v2\n\n{}\n\nargv: `{}`\n\n"
                        "SHOULD [mass calibration]: at initialization the per-head median on bare training reply positions is 7.5%. "
                        "TODO validate: prefix reaches +0.75 after removing mass starvation; at matched effect, adding sound targets "
                        "lowers middle-layer LoRA's false pushback without increasing damage. Report nearest observed ±0.05 separately from interpolation.",
                        QUESTION, shlex.join(sys.argv))
            _train_and_generate(out, args)
        elif args.stage == "judge":
            grids = json.loads((out / "grids.json").read_text())
            assert all(m in grids for m in CANDIDATES)
            run_judge(out, grids, prior_cache=(V1 / "jev.jsonl",))
        else:
            _refine(out, args)
    except Exception:
        logger.exception("\n\n## Failed: {}\n\n{}", args.stage, out / "run.md")
        raise


if __name__ == "__main__":
    main()
