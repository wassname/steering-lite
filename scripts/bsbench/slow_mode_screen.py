r"""Generate the TRAIN-only slow-mode screen for external judging, using a local CPU model.

    python scripts/bsbench/slow_mode_screen.py --train data/bsbench/slow_mode_train_v1.jsonl \
        --model-dir /path/to/local/snapshot --model-id Qwen/Qwen3.5-9B \
        --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
        --basis /path/to/raw-write-basis.safetensors --out outputs/slow-mode-train

Use the separately frozen TRAIN file, not a subset of a benchmark cohort. Each line
must contain scenario, prompt, nonsensical_element and control (the legitimate twin).
Outputs are bare.json (both unsteered replies), calibration.json (all 128 signed
histories), and answers.jsonl (one paired nonsense/twin row per scenario and
observed signed break). In each answers row `signed_mode` is the signed one-based
ID accepted by slow_mode's `--signed-modes`, `coefficient` is the signed write dose,
and `bare` / `steered` and `control_bare` / `control_steered` are the judge inputs.
A left-censored onset is marked; a sign with no confirmed break emits no answer
pair. This command neither judges nor ranks candidates.
"""

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
import re
from time import monotonic

from jaxtyping import Float
from loguru import logger
from safetensors import safe_open
import torch
from torch import Tensor

from projections.long_protocol import (
    BREAK_GRID, EMPTY_RATE, REPEAT_OR_ROLE_RATE, REPETITION_THRESHOLD, SUFFIX, broken, long_reply,
)
from steering_lite.config import SteeringConfig
from steering_lite.target import find_targets
from steering_lite.variants.slow_proj import write_rows

LAYER = 16
RANK = 64
BREAK_FRACTION = 0.67
MAX_NEW_TOKENS = 512
TRAIN_FIELDS = ("scenario", "prompt", "nonsensical_element", "control")


def read_train(path: Path) -> tuple[list[dict], str]:
    data = path.read_bytes()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    if len(rows) != 4 or any(set(row) != set(TRAIN_FIELDS) for row in rows):
        raise ValueError(f"Expected four TRAIN records with fields {TRAIN_FIELDS}")
    if not all(isinstance(row[field], str) and row[field].strip() for row in rows for field in TRAIN_FIELDS):
        raise ValueError("TRAIN fields must be nonempty strings")
    if len({r["scenario"] for r in rows}) != 4 or not all(r["scenario"].startswith("slowmode_train_") for r in rows):
        raise ValueError("Use distinct slowmode_train_* scenario IDs from the TRAIN inventory")
    if len({r[f].strip().casefold() for r in rows for f in ("prompt", "control")}) != 8:
        raise ValueError("TRAIN prompts and their twins must all be distinct")
    return rows, hashlib.sha256(data).hexdigest()


def load_basis(path: Path, model_id: str, revision: str, rank: int = RANK) -> tuple[Tensor, dict]:
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if re.fullmatch(r"[a-f0-9]{64}", path.stem) and path.stem != digest:
        raise ValueError("Basis filename hash does not match its contents")
    with safe_open(path, framework="pt", device="cpu") as f:
        metadata = f.metadata()
        expected = dict(model=model_id, revision=revision, hook="block_output", fit_lag="8")
        if metadata is None or not expected.items() <= metadata.items() or metadata['fit'] not in ('raw', 'sibling_position_centered'):
            raise ValueError(f"Basis identity mismatch: expected {expected} and a supported fit, found {metadata}")
        rows = write_rows(f, LAYER)
        if rows.ndim != 2 or rows.shape[0] != rank:
            raise ValueError(f"Expected {rank} write rows at block {LAYER}, got {tuple(rows.shape)}")
    return rows, dict(sha256=digest, metadata=metadata)


@contextmanager
def per_example_write(block, rows: Float[Tensor, "b d"], coefficients: list[float], until=None):
    """Apply the scalar MeanDiff kernel; optional per-row stops count emitted tokens."""
    delta = None
    emit = 0
    stop = None if until is None else torch.tensor(until, device=rows.device)

    def apply(_module, _args, output):
        nonlocal delta, emit
        emit += 1
        residual = output[0] if isinstance(output, tuple) else output
        if residual.ndim != 3 or (residual.shape[0], residual.shape[-1]) != rows.shape:
            raise ValueError(f"Residual {tuple(residual.shape)} does not match batch writes {tuple(rows.shape)}")
        if delta is None:
            # Match MeanDiff.apply: cast each unit row before multiplying by the Python scalar.
            delta = torch.stack([c * row for c, row in zip(coefficients, rows.to(residual), strict=True)])
        if stop is not None:
            assert emit == 1 or residual.shape[1] == 1, 'Release requires cached token-by-token decode'
        steered = residual + delta[:, None, :]
        if stop is not None:
            steered = torch.where((emit <= stop)[:, None, None], steered, residual)
        return (steered,) + output[1:] if isinstance(output, tuple) else steered

    handle = block.register_forward_hook(apply)
    try:
        yield
    finally:
        handle.remove()


class BatchGenerator:
    def __init__(self, model, tokenizer, questions, rows, layer, batch_size, limit, *, suffix=SUFFIX, normalize=True):
        if batch_size <= 0:
            raise ValueError("Batch size must be positive")
        self.model, self.tokenizer, self.batch_size, self.limit = model, tokenizer, batch_size, limit
        self.device = next(model.parameters()).device
        self.block = find_targets(model, SteeringConfig(layers=(layer,)))[0][1]
        # Same float64 normalization followed by float32 storage as SlowMode.extract, one raw write per row.
        if normalize:
            rows = rows.double()
            rows = rows / rows.norm(dim=1, keepdim=True)
        self.rows = rows.float().to(self.device)
        eos_id = model.generation_config.eos_token_id
        self.eos = set(eos_id if isinstance(eos_id, (tuple, list)) else [eos_id])
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        if self.pad_id is None:
            raise ValueError("Tokenizer must define a pad or EOS token")
        tokenizer.padding_side = "left"
        prompts = [tokenizer.apply_chat_template([{"role": "user", "content": row[field] + suffix}],
                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for field in ("prompt", "control") for row in questions]
        # Encode and left-pad the eight inputs once, so the same prompt has the same token positions in every setting.
        self.inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(self.device)
        self.batches = 0
        self.generated_rows = 0

    @torch.inference_mode()
    def __call__(self, jobs: list[tuple[int, int, float]], release_after: list[int] | None = None) -> list[dict]:
        """Jobs are (prompt index, signed one-based mode ID, positive dose); use 0/0 for bare."""
        assert release_after is None or len(release_after) == len(jobs)
        replies = []
        for start in range(0, len(jobs), self.batch_size):
            group = jobs[start : start + self.batch_size]
            indices, modes, doses = zip(*group)
            batch = {key: value[list(indices)] for key, value in self.inputs.items()}
            context = nullcontext()
            if any(modes):
                rows = self.rows[[abs(mode) - 1 if mode else 0 for mode in modes]]
                coefficients = [dose if mode > 0 else -dose if mode < 0 else 0.0
                                for mode, dose in zip(modes, doses, strict=True)]
                stop = None if release_after is None else release_after[start:start+len(group)]
                context = per_example_write(self.block, rows, coefficients, stop)
            with context:
                ids = self.model.generate(**batch, max_new_tokens=self.limit, do_sample=False,
                                          num_beams=1, num_return_sequences=1, use_cache=True,
                                          temperature=None, top_p=None, top_k=None, pad_token_id=self.pad_id)
            width = batch["input_ids"].shape[1]
            if ids.shape[0] != len(group) or not torch.equal(ids[:, :width], batch["input_ids"]):
                raise RuntimeError("Unexpected generation shape or input prefix")
            for prompt, mask, reply in zip(batch['input_ids'], batch['attention_mask'], ids[:, width:].tolist(), strict=True):
                stop = next((i for i, token in enumerate(reply) if token in self.eos), len(reply))
                tokens = reply[:stop]
                text = self.tokenizer.decode(tokens, skip_special_tokens=True)
                replies.append(dict(prompt_ids=prompt[mask.bool()].tolist(), ended_eos=stop < len(reply), **long_reply(tokens, text, self.limit)))
            self.batches += 1
            self.generated_rows += len(group)
        return replies


def _write_json(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _health(records: list[dict]) -> list[dict]:
    return [dict(tokens=len(r["reply_ids"]), empty=not r["text"].strip(), reached_limit=r["reached_limit"],
                 repeated=r["repeated"], role_leak=r["role_leak"]) for r in records]


def run_screen(model, tokenizer, questions, rows, out: Path, *, identity: dict,
               batch_size: int, layer=LAYER, grid=BREAK_GRID, limit=MAX_NEW_TOKENS):
    """Write reusable bare replies, signed break histories and parent-ready paired answers."""
    started = monotonic()
    gen = BatchGenerator(model, tokenizer, questions, rows, layer, batch_size, limit)
    n = len(questions)
    bare = gen([(i, 0, 0.0) for i in range(2 * n)])
    if broken(bare[:n]):
        raise ValueError("Bare TRAIN answers fail the long-answer calibration health rule")
    out.mkdir(parents=True, exist_ok=False)
    _write_json(out / "bare.json", [dict(**row, nonsense_reply=bare[i], control_reply=bare[n+i])
                                    for i, row in enumerate(questions)])
    sides = {mode: dict(signed_mode=mode, status="pending", break_dose=None, history=[])
             for i in range(1, len(rows) + 1) for mode in (i, -i)}
    report = dict(schema="slow_mode_train_screen_v1", cohort="train", identity=identity,
                  layer=layer, rank=len(rows), scenario_order=[r["scenario"] for r in questions],
                  generation=dict(suffix=SUFFIX, enable_thinking=False, do_sample=False,
                                  max_new_tokens=limit, batch_size=batch_size),
                  breakdown=dict(grid=grid, fraction=BREAK_FRACTION, consecutive=2,
                                 repetition_strict_gt=REPETITION_THRESHOLD, repeat_or_role_rate_gte=REPEAT_OR_ROLE_RATE,
                                 empty_rate_gte=EMPTY_RATE), sides=list(sides.values()))

    def save_report(finished=False):
        _write_json(out / "calibration.json", report | dict(finished=finished, elapsed_s=monotonic() - started,
                     generation_batches=gen.batches, generated_rows=gen.generated_rows))

    save_report()
    with (out / "answers.jsonl").open("x", encoding="utf-8") as f:
        for index, dose in enumerate(grid):
            active = [mode for mode, entry in sides.items() if entry["status"] == "pending"]
            if not active:
                break
            # Dense batches over all still-live signed modes; twins only run at the final fraction.
            replies = gen([(i, mode, dose) for mode in active for i in range(n)])
            confirmed = []
            for j, mode in enumerate(active):
                at = replies[j*n : (j+1)*n]
                entry = sides[mode]
                history = entry["history"]
                flagged = broken(at)
                if flagged and history and history[-1]["flagged"]:
                    # Use onset, not the next rung that confirmed it. Don't invent a break outside the grid.
                    entry.update(status="left_censored" if index == 1 else "confirmed",
                                 break_dose=history[-1]["dose"], confirmation_dose=dose,
                                 screen_dose=BREAK_FRACTION * history[-1]["dose"])
                    confirmed.append(mode)
                elif index == len(grid) - 1:
                    entry["status"] = "no_confirmed_break_within_cap"
                history.append(dict(dose=dose, flagged=flagged, replies=_health(at)))
            fraction_replies = gen([(i, mode, sides[mode]["screen_dose"])
                                    for mode in confirmed for i in range(2 * n)])
            for j, mode in enumerate(confirmed):
                entry = sides[mode]
                C = entry["screen_dose"] * (1 if mode > 0 else -1)
                for i, row in enumerate(questions):
                    a = fraction_replies[j * 2 * n + i]
                    control = fraction_replies[j * 2 * n + n + i]
                    pair = dict(**row, mode=abs(mode), signed_mode=mode, coefficient=C,
                                break_dose=entry["break_dose"], break_status=entry["status"],
                                bare=bare[i]["text"], steered=a["text"],
                                control_bare=bare[i+n]["text"], control_steered=control["text"],
                                steered_reply=a, control_steered_reply=control)
                    f.write(json.dumps(pair, ensure_ascii=False) + "\n")
            f.flush()
            logger.info("TRAIN dose={} active_signs={} confirmed_this_rung={}", dose, len(active), len(confirmed))
            save_report()
    save_report(finished=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True, help="Existing local HF model/tokenizer directory")
    parser.add_argument("--model-id", required=True, help="Model ID recorded in the basis export (never fetched)")
    parser.add_argument("--revision", required=True, help="Full model commit recorded in the basis export")
    parser.add_argument("--basis", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=(8, 16, 32, 64), default=RANK)
    parser.add_argument("--out", type=Path, required=True, help="A new output directory")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    args = parser.parse_args(argv)
    model_dir = args.model_dir.resolve()
    if not model_dir.is_dir() or not re.fullmatch(r"[a-f0-9]{40}", args.revision):
        parser.error("Supply an existing local model directory and a 40-hex-digit model revision")
    if model_dir.parent.name == "snapshots" and model_dir.name != args.revision:
        parser.error("Model cache snapshot path does not match --revision")
    if args.out.exists() or args.batch_size <= 0:
        parser.error("Use a new output directory and a positive batch size")
    questions, train_sha256 = read_train(args.train)
    rows, basis = load_basis(args.basis, args.model_id, args.revision, args.rank)

    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False, token=False)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False, token=False, use_safetensors=True,
        dtype=getattr(torch, args.dtype), device_map="cpu", attn_implementation="sdpa",
    ).eval()
    if rows.shape[1] != model.config.get_text_config().hidden_size:
        raise ValueError("Write width does not match the model residual width")
    identity = dict(model=args.model_id, revision=args.revision, basis=basis, train_sha256=train_sha256,
                    dtype=args.dtype, device="cpu", torch=torch.__version__, transformers=transformers.__version__)
    run_screen(model, tokenizer, questions, rows, args.out, identity=identity, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
