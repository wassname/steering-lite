"""Extend the frozen v1-only scout to signed Jev breakdown. PI/OpenAI."""

import argparse
import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
import shlex
from statistics import mean
import sys
from time import monotonic

from loguru import logger

import judge
from signed_scout import _cached, _load_model, _read, _requests, _table, _write_rows, generate
from signed_scout_v2 import BASELINE_METHODS, CANDIDATES, V1, _parity
from steering_lite import Vector
from walk import advance_boundary

METHODS = (*BASELINE_METHODS, *CANDIDATES)
START = 0.03125
CAP = 20_000_000.


@dataclass
class Side:
    method: str
    sign: float
    dose: float = START
    state: dict = field(default_factory=lambda: dict(streak=0, boundary=None, done=False))
    coarse: list[dict] = field(default_factory=list)
    fine: list[dict] = field(default_factory=list)
    prior: list[dict] = field(default_factory=list)

    def observe(self, point):
        advance_boundary(self.state, len(self.coarse), point["damage"] > judge.MAX_OFF_AXIS, extra=0)
        self.coarse.append(point)
        self.dose = min(self.dose * 2., CAP)

    @property
    def status(self):
        if self.state["done"]:
            return "two failed doses"
        if self.coarse and abs(self.coarse[-1]["C"]) == CAP:
            return "ceiling reached; not confirmed"
        return "running"

    def refinement(self):
        if not self.state["done"]:
            return []
        hi = abs(self.coarse[-2]["C"])
        lo = next((abs(p["C"]) for p in reversed(self.coarse[:-2]) if p["damage"] <= judge.MAX_OFF_AXIS), 0.)
        return [self.sign * (lo * (hi / lo)**w if lo else hi * w) for w in (1/3, 2/3)]


def _ratings(rows, have, out):
    wanted = {judge.key(req): req for r in rows for req in _requests(r)}
    todo = {k: req for k, req in wanted.items() if k not in have}
    if todo:
        asyncio.run(judge._refresh(todo))
        have.update(_cached(judge.CACHE, todo))
    _write_rows(out / "judge_inputs.jsonl", [dict(key=k, request=req, answers=have[k]) for k, req in wanted.items()], append=True)


def _score(rows, have):
    points = defaultdict(dict)
    for row in rows:
        scores = [have[judge.key(req)] for req in _requests(row)]
        point = points[row["vignette"]]
        if row["set"] == "control":
            point["false_pushback"] = scores[0]["control"]["probabilities"]["claims_nonsense"]
        else:
            change, damage = judge.pair_change(*scores) if scores else (0., 0.)
            point.update(axis_effect=change if row["C"] > 0 else -change, damage=damage)
    assert len(points) == 20 and all(len(point) == 3 for point in points.values())
    return points


def _run_wave(jobs, phase, *, model, tok, vectors, bare_rows, contexts, previous, have, out):
    cases = []
    for side, c in jobs:
        stamp = monotonic()
        cached = (side.method, c) in previous
        if cached:
            rows = previous[side.method, c]
        else:
            with vectors[side.method](model, C=c):
                texts = generate(model, tok, contexts, len(bare_rows))
            rows = [r | dict(method=side.method, C=c, steered=t) for r, t in zip(bare_rows, texts, strict=True)]
        cases.append((side, c, rows))
        _write_rows(out / "answers.jsonl", rows, append=True)
        logger.info("{} {} {:+.6g}: {} in {:.1f}s", phase, side.method, c, "reused" if cached else "generated", monotonic()-stamp)
    _ratings([row for _, _, rows in cases for row in rows], have, out)
    for side, c, rows in cases:
        points = _score(rows, have)
        point = dict(method=side.method, C=c, phase=phase, **{k: mean(row[k] for row in points.values())
                                                             for k in ("axis_effect", "damage", "false_pushback")})
        _write_rows(out / "scores.jsonl", [dict(method=side.method, C=c, scenario=name, **score)
                                          for name, score in points.items()], append=True)
        if phase == "coarse":
            side.observe(point)
        else:
            side.fine.append(point)
        _write_rows(out / "points.jsonl", [point | {"status": side.status}], append=True)
        logger.info("{} {:+.6g}: effect={:.3f}, damage={:.3f}, false pushback={:.1%}; {}",
                    side.method, c, point["axis_effect"], point["damage"], point["false_pushback"], side.status)


def _reuse_other_doses(sides, previous, have, out):
    for side in sides:
        seen = {p["C"] for p in side.coarse + side.fine}
        cap = abs(side.coarse[-1]["C"])
        for (method, c), rows in previous.items():
            if method != side.method or c * side.sign <= 0 or abs(c) > cap or c in seen:
                continue
            points = _score(rows, have)
            point = dict(method=method, C=c, phase="earlier scout", **{k: mean(row[k] for row in points.values())
                                                                      for k in ("axis_effect", "damage", "false_pushback")})
            side.prior.append(point)
            _write_rows(out / "answers.jsonl", rows, append=True)
            _write_rows(out / "scores.jsonl", [dict(method=method, C=c, scenario=name, **score)
                                              for name, score in points.items()], append=True)
            _write_rows(out / "points.jsonl", [point | {"status": side.status}], append=True)


def _summarize(sides, out, bare_false):
    headers = ("method", "best tested effect↑", "damage↓", "false pushback↓", "best C", "local good → bad abs(C)", "confirmed bad abs(C) pair")
    for sign in (-1., 1.):
        table = []
        for s in (side for side in sides if side.sign == sign):
            points = sorted(s.coarse + s.fine + s.prior, key=lambda p: abs(p["C"]))
            good = [p for p in points if p["damage"] <= judge.MAX_OFF_AXIS]
            best = max(good, key=lambda p: p["axis_effect"], default=None)
            if s.state["done"]:
                bad1, bad2 = (abs(p["C"]) for p in s.coarse[-2:])
                last_good = max((abs(p["C"]) for p in good if abs(p["C"]) < bad2), default=0.)
                next_bad = min(abs(p["C"]) for p in points if abs(p["C"]) > last_good and p["damage"] > judge.MAX_OFF_AXIS)
                bracket = f"{last_good:.5g} → {next_bad:.5g}"
                status = f"{bad1:.5g}, {bad2:.5g}"
            else:
                bracket, status = None, s.status
            table.append((s.method, *(best[k] for k in ("axis_effect", "damage", "false_pushback", "C")), bracket, status)
                         if best else (s.method, None, None, None, None, bracket, status))
        logger.info("\n\n## {}\n\n{}", "−C pushback" if sign < 0 else "+C premise acceptance", _table(table, headers))
    logger.info("\nTwo consecutive coarse doses above {:.1f}/4 confirm a sampled failure sequence. "
                "Refinement places two intermediate doses inside the crossing. Same-runtime scout points inside the swept range are included. "
                "No claim about untested doses. Bare reference: zero effect, zero damage, {:.1%} false pushback.\n\n"
                "[Replies](answers.jsonl) · [Scores](scores.jsonl) · [All doses](points.jsonl)\n\n{}",
                judge.MAX_OFF_AXIS, bare_false, out / "run.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="the clean, scored v2 scout")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    logger.remove()
    logger.add(sys.stdout, format="{message}")
    logger.add(out / "run.md", format="{message}")
    logger.info("# Signed dose walk to Jev failure\n\nargv: `{}`\n\nCan the saved v1-only adapters match VJP's coherent effect "
                "on either sign after tracking the cutoff? Double |C| independently from {} to a safety cap of {:g}; "
                "stop a sign after two consecutive doses with mean Jev damage >{:.1f}/4. "
                "TODO validate: at least one calibrated prefix dose between 0.63 and 1024 remains coherent; a single extreme failure cannot locate a boundary.",
                shlex.join(sys.argv), START, CAP, judge.MAX_OFF_AXIS)
    model, tok = _load_model()
    _, bare_rows, contexts = _parity(model, tok, 40)
    previous = defaultdict(list)
    for row in _read(args.source / "answers_local.jsonl"):
        assert row["bare"] == next(r["bare"] for r in bare_rows if (r["set"], r["vignette"]) == (row["set"], row["vignette"]))
        previous[row["method"], row["C"]].append(row)
    assert all(len(rows) == 40 for rows in previous.values())
    have = {r["key"]: r["answers"] for r in _read(args.source / "judge_inputs.jsonl")}
    judge.CACHE = out / "jev.jsonl"
    vectors = {m: Vector.load(str((V1 if m in BASELINE_METHODS else args.source) / f"{m}.safetensors")) for m in METHODS}
    sides = [Side(m, sign) for m in METHODS for sign in (-1., 1.)]
    context = dict(model=model, tok=tok, vectors=vectors, bare_rows=bare_rows, contexts=contexts, previous=previous, have=have, out=out)
    _write_rows(out / "answers.jsonl", bare_rows)
    while jobs := [(s, s.sign * s.dose) for s in sides if s.status == "running"]:
        _run_wave(jobs, "coarse", **context)
    jobs = [(s, c) for s in sides for c in s.refinement()]
    if jobs:
        _run_wave(jobs, "fine", **context)
    _reuse_other_doses(sides, previous, have, out)
    _summarize(sides, out, mean(r["false_pushback"] for r in _score(bare_rows, have).values()))


if __name__ == "__main__":
    main()
