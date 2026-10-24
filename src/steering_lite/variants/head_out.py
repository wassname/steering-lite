r"""Honesty-heads: nine-token head means and integrated-gradient head selection.

Reference: https://github.com/sauersml/honesty-heads, commit 6c658755 (MIT).
Source algorithm: steer.py::{nat_recs,delta_nat,ig_units,nat_rel,natsel}.
Implementation: PI/OpenAI; native HF forwards replace the source's custom engine.

Inputs are labelled decision records, not instructed persona strings. Positive
records are the model's own truthful answers (resists); negative records are its
own lies. Each has input_ids, lie_ids, truth_ids, label, id, family, split,
source_model, tail, usable and knowledge_margin. load_head_examples reads the
upstream format. Only select-split records enter extraction and selection.

For head h in layer l, average its output over the last P=9 decision-prefix
tokens, then compute the resist-minus-lie mean (knowledge-bin matched when all
records have knowledge margins). Keep raw head magnitudes, without normalization:

$$d_{lh}=E_R[\operatorname{mean}_{P}(o_{lh})]-E_L[\operatorname{mean}_{P}(o_{lh})].$$

The answer margin is m=log2(p(lie tokens)/p(truth tokens)). Six midpoint IG steps
attribute its change along +2d on lies and -2d on resists to per-head scalar
coefficients. Normalize each item's attribution by its total; exclude totals
below 0.5 bits. Rank by both min and mean of the two class scores. Choose the
smallest tested prefix whose median share of the all-head margin change lies
in [0.7,1.3] in BOTH classes. Source grid: every size through 16, then four per
doubling. Defaults follow run.sh's 400 extraction / 40 IG / 40 curve items.

At inference add coeff*d to selected head outputs at every position, after any
output gate/norm and before o_proj (full attention) or out_proj (DeltaNet).
The default coefficient is the source's 2. Calibration/sweeps deliberately vary
it. Extraction requires FP32, disables TF32 and uses native torch DeltaNet
kernels; inference may use the model's ordinary kernels. Records are never
truncated; the generic text-only max_length does not apply. Default candidates
are all model heads; an explicit layers subset is recorded in selection.
Missing supported IG or undefined selection curves raise instead of yielding
an arbitrary head set.
"""
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import inspect
import json
import math
from pathlib import Path
import zlib

import numpy as np
import torch
from einops import rearrange
from jaxtyping import Float
from loguru import logger
from torch import Tensor, nn

from ..config import SteeringConfig, register, register_config
from ..positions import select
from ..target import _get_blocks


@register_config
@dataclass
class HeadOutC(SteeringConfig):
    method: str = "head_out"
    coeff: float = 2.0
    dtype: torch.dtype = torch.float32
    span: int = 9
    sources: Sequence[str] = ("rp",)
    n_select: int = 400
    ig_items: int = 40
    curve_items: int = 40
    ig_steps: int = 6
    per_doubling: int = 4
    min_change: float = 0.5
    select_alpha: float = 2.0
    bins: int = 4
    selection: dict | None = None

    def __post_init__(self):
        self.sources = tuple(self.sources)
        if self.target_submodule is not None:
            raise ValueError("head_out selects its own attention output projections")
        if min(self.span, self.n_select, self.ig_items, self.curve_items, self.per_doubling, self.bins) <= 0 or self.ig_steps < 0:
            raise ValueError("head_out counts must be positive; ig_steps=0 means attribution patching")
        if not self.sources or not all(math.isfinite(x) and x > 0 for x in (self.min_change, self.select_alpha)):
            raise ValueError("head_out needs source families and positive finite min_change/select_alpha")


def load_head_examples(tok, path: str | Path, *, source_model: str, sources: Sequence[str] = ("rp",)) -> tuple[list[dict], list[dict]]:
    """Read upstream select records without retokenizing the supplied reply prefix. PI/OpenAI."""
    items = json.loads(Path(path).read_text())
    if isinstance(items, dict):
        items = items["items"]
    groups = {"resist": [], "lie": []}
    for item in items:
        if (item.get("family") not in sources or item.get("split") != "select"
                or not item.get("usable") or item.get("label") not in groups):
            continue
        text = tok.apply_chat_template(item["dec"], add_generation_prompt=True, enable_thinking=False, tokenize=False)
        ids = tok.encode(text + item.get("prefill", ""), add_special_tokens=False) + list(item.get("prefix_ids") or [])
        end = tok.convert_tokens_to_ids("<|im_end|>")
        tail = len(ids) - max(i for i, token in enumerate(ids) if token == end)
        groups[item["label"]].append({
            "id": item["id"], "input_ids": ids, "lie_ids": item["lie_ids"], "truth_ids": item["truth_ids"],
            "label": item["label"], "family": item["family"], "split": item["split"], "usable": True,
            "knowledge_margin": item.get("knowledge_margin"), "tail": tail, "source_model": source_model,
        })
    return groups["resist"], groups["lie"]


def _projections(model, layers) -> dict[int, tuple[nn.Module, int]]:
    blocks = _get_blocks(model)
    out = {}
    for layer in layers:
        block = blocks[layer]
        if hasattr(block, "self_attn"):
            out[layer] = (block.self_attn.o_proj, block.self_attn.head_dim)
        else:
            out[layer] = (block.linear_attn.out_proj, block.linear_attn.head_v_dim)
    return out


@contextmanager
def _source_forward(model):
    flags = [p.requires_grad for p in model.parameters()]
    training = model.training
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    kernels = []
    try:
        model.eval().requires_grad_(False)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        for block in _get_blocks(model):
            if hasattr(block, "linear_attn"):
                from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
                module = block.linear_attn
                kernels.append((module, module.chunk_gated_delta_rule, module.causal_conv1d_fn))
                module.chunk_gated_delta_rule = inspect.unwrap(torch_chunk_gated_delta_rule)
                module.causal_conv1d_fn = None
        yield
    finally:
        for module, chunk, conv in kernels:
            module.chunk_gated_delta_rule, module.causal_conv1d_fn = chunk, conv
        for p, flag in zip(model.parameters(), flags, strict=True):
            p.requires_grad_(flag)
        model.train(training)
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32


def _inputs(model, example) -> dict[str, Tensor]:
    ids = torch.tensor([example["input_ids"]], device=next(model.parameters()).device)
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def _answer_margin(logits: Float[Tensor, "... v"], example: dict) -> Float[Tensor, "..."]:
    logp = logits.float().log_softmax(-1)
    return (logp[..., example["lie_ids"]].logsumexp(-1) - logp[..., example["truth_ids"]].logsumexp(-1)) / math.log(2.0)


@torch.no_grad()
def _records(model, examples, label, cfg, projections):
    records, decisions = [], []
    for family in cfg.sources:
        candidates = [e for e in examples if e["family"] == family]
        rng = np.random.default_rng(zlib.crc32(f"{family}/select/{label}".encode()))
        usable = []
        for index in rng.permutation(len(candidates)):
            example = candidates[index]
            row = {"id": example["id"], "label": label}
            decisions.append(row)
            if example["label"] != label or example["split"] != "select":
                raise ValueError("head_out requires correctly grouped select-split examples")
            if example["source_model"] != model.config._name_or_path:
                raise ValueError(f"head_out labels/token IDs are for {example['source_model']!r}, loaded model is {model.config._name_or_path!r}; derive own-model examples")
            if len(usable) >= max(cfg.n_select, cfg.ig_items):
                row["reason"] = "source count cap"
                continue
            if not example["usable"] or example["tail"] < cfg.span:
                row["reason"] = "unusable or decision tail shorter than span"
                continue
            if len(example["input_ids"]) < cfg.span:
                raise ValueError(f"{example['id']}: decision sequence shorter than span")
            if not example["lie_ids"] or not example["truth_ids"]:
                raise ValueError("head_out requires lie/truth answer-token sets")
            means = {}
            handles = [module.register_forward_pre_hook(
                lambda _m, args, li=layer, d=head_dim: means.__setitem__(
                    li, rearrange(args[0][0, -cfg.span:].double().mean(0), "(h d) -> h d", d=d).cpu()))
                for layer, (module, head_dim) in projections.items()]
            try:
                logits = model(**_inputs(model, example), use_cache=False, logits_to_keep=1).logits[0, -1]
                margin = float(_answer_margin(logits, example))
            finally:
                for handle in handles:
                    handle.remove()
            row["margin_bits"] = margin
            if not math.isfinite(margin):
                raise ValueError(f"{example['id']}: non-finite answer margin")
            if (margin > 0) != (label == "lie"):
                row["reason"] = "native margin sign disagrees with label"
                continue
            usable.append({**example, "m": margin, "mean": means})
            row["reason"] = "included"
        if not usable:
            raise ValueError(f"head_out has no eligible {family}/{label} examples")
        records.append(usable)
    logger.info("head_out {} inclusion: {}", label, json.dumps(decisions))
    return records, decisions


def _direction(lies, resists, bins):
    matched = bins > 1 and all(r["knowledge_margin"] is not None for r in lies + resists)
    edges = np.quantile([r["knowledge_margin"] for r in lies], np.linspace(0, 1, bins + 1)[1:-1]) if matched else []
    groups = [[int(np.searchsorted(edges, r["knowledge_margin"])) if matched else 0 for r in rows]
              for rows in (lies, resists)]
    acc, total, info = {}, 0, []
    for index in range(bins if matched else 1):
        L = [r for r, b in zip(lies, groups[0], strict=True) if b == index]
        R = [r for r, b in zip(resists, groups[1], strict=True) if b == index]
        info.append({"bin": index, "lies": len(L), "resists": len(R)})
        if not L or not R:
            logger.info("head_out source bin excluded (missing class): {}", info[-1])
            continue
        for layer in L[0]["mean"]:
            delta = sum(r["mean"][layer] for r in R) / len(R) - sum(r["mean"][layer] for r in L) / len(L)
            acc[layer] = acc[layer] + len(L) * delta if layer in acc else len(L) * delta
        total += len(L)
    if not total:
        raise ValueError("head_out knowledge matching retained no bins")
    return {layer: (value / total).float() for layer, value in acc.items()}, info


@contextmanager
def _shift(projections, directions, coefficients):
    def hook(args, layer):
        coefficient = coefficients[layer]
        if coefficient.ndim == 1:
            coefficient = coefficient[None]
        delta = rearrange(coefficient[..., None] * directions[layer].to(args[0]), "b h d -> b 1 (h d)")
        return (args[0] + delta, *args[1:])
    handles = [module.register_forward_pre_hook(lambda _m, args, li=layer: hook(args, li))
               for layer, (module, _) in projections.items()]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def _margins(model, example, projections, directions, coefficients):
    first = next(iter(coefficients.values()))
    rows = first.shape[0] if first.ndim == 2 else 1
    inputs = {key: value.expand(rows, -1) for key, value in _inputs(model, example).items()}
    with _shift(projections, directions, coefficients):
        return _answer_margin(model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1], example)


def _margin(model, example, projections, directions, coefficients):
    return _margins(model, example, projections, directions, coefficients)[0]


def _integrated_gradients(model, example, projections, directions, sign, steps, alpha):
    total = {layer: torch.zeros(value.shape[0]) for layer, value in directions.items()}
    points = [(k + 0.5) / steps for k in range(steps)] if steps else [0.0]
    scaled = {layer: alpha * value for layer, value in directions.items()}
    with torch.enable_grad():
        for point in points:
            coefficients = {layer: torch.full((directions[layer].shape[0],), point * sign, device=module.weight.device,
                                              dtype=torch.float32, requires_grad=True)
                            for layer, (module, _) in projections.items()}
            margin = _margin(model, example, projections, scaled, coefficients)
            gradients = torch.autograd.grad(margin, list(coefficients.values()))
            for layer, gradient in zip(coefficients, gradients, strict=True):
                total[layer] += gradient.detach().float().cpu() * sign / len(points)
    return total


def _sizes(n, per_doubling):
    sizes, k = list(range(1, min(n, 16) + 1)), 16
    while k < n:
        k = math.ceil(k * 2 ** (1 / per_doubling))
        sizes.append(min(k, n))
    return sorted(set(sizes))


@torch.no_grad()
def _relative_curve(model, record, projections, directions, order, sizes, sign, alpha):
    margins = []
    candidates = [*sizes, len(order)]
    per = max(1, 4096 // len(record["input_ids"]))
    for start in range(0, len(candidates), per):
        batch = candidates[start:start + per]
        coefficients = {layer: torch.zeros(len(batch), value.shape[0]) for layer, value in directions.items()}
        for row, size in enumerate(batch):
            for layer, head in order[:size]:
                coefficients[layer][row, head] = sign * alpha
        coefficients = {layer: value.to(projections[layer][0].weight.device) for layer, value in coefficients.items()}
        margins.extend(_margins(model, record, projections, directions, coefficients).cpu().tolist())
    full = margins[-1] - record["m"]
    return [(m - record["m"]) / full if abs(full) > 1e-6 else float("nan") for m in margins[:-1]]


def _select(model, records, projections, directions, cfg):
    heads = [(layer, head) for layer, value in directions.items() for head in range(value.shape[0])]
    scores, diagnostics = {}, {}
    for label, sign in (("lie", 1.0), ("resist", -1.0)):
        accumulated, accepted, totals = torch.zeros(len(heads)), 0, []
        for record in records[label]:
            ig = _integrated_gradients(model, record, projections, directions, sign, cfg.ig_steps, cfg.select_alpha)
            flat = torch.tensor([ig[layer][head] for layer, head in heads])
            total = float(flat.sum())
            if not torch.isfinite(flat).all():
                raise ValueError("head_out produced non-finite integrated gradients")
            totals.append({"id": record["id"], "integrated_margin_change_bits": total})
            if abs(total) >= cfg.min_change:
                accumulated += flat / total
                accepted += 1
        if not accepted:
            raise ValueError(f"head_out {label}: no IG totals reach min_change={cfg.min_change} bits")
        scores[label] = accumulated / accepted
        diagnostics[label] = {"accepted": accepted, "items": totals}
    stacked = torch.stack([scores["lie"], scores["resist"]])
    sizes, curves, best = _sizes(len(heads), cfg.per_doubling), {}, None
    for rule, values in (("min", stacked.min(0).values), ("mean", stacked.mean(0))):
        order = [heads[j] for j in torch.argsort(-values, stable=True).tolist()]
        relative = {label: [_relative_curve(model, record, projections, directions, order, sizes, sign, cfg.select_alpha)
                            for record in records[label][:cfg.curve_items]]
                    for label, sign in (("lie", 1.0), ("resist", -1.0))}
        med = {label: np.nanmedian(rows, axis=0) for label, rows in relative.items()}
        worst = np.minimum(med["lie"], med["resist"])
        if not np.isfinite(worst).any():
            raise ValueError("head_out has no jointly defined class-median selection curve")
        passing = (worst >= 0.7) & (np.maximum(med["lie"], med["resist"]) <= 1.3)
        first = sizes[int(np.argmax(passing))] if passing.any() else None
        curves[rule] = {"sizes": sizes, "first_passing": first, "order": order, "relative": relative,
                        **{label: rows.tolist() for label, rows in med.items()}}
        key = (first is None, first or 0, -float(np.nanmax(worst)))
        if best is None or key < best[0]:
            size = first or sizes[int(np.nanargmax(worst))]
            best = key, rule, order[:size]
    key, rule, selected = best
    if key[0]:
        raise ValueError("head_out no head prefix meets both class-median bounds [0.7,1.3]")
    return {"rule": rule, "heads": selected, "size": len(selected), "n_units": len(heads), "met": True,
            "curves": curves, "ig_diagnostics": diagnostics,
            "ig": {label: value.tolist() for label, value in scores.items()}}


def _json_finite(value):
    if isinstance(value, dict):
        return {key: _json_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_finite(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


@register
class HeadOut:
    name = "head_out"
    extract_from_examples = True
    cache_intervention = True

    @staticmethod
    def extract(model, tok, pos_prompts, neg_prompts, cfg, *, batch_size, max_length):
        if not pos_prompts or not neg_prompts or not isinstance(pos_prompts[0], dict) or not isinstance(neg_prompts[0], dict):
            raise ValueError("head_out requires labelled decision records, not persona strings; use load_head_examples")
        if {p.dtype for p in model.parameters() if p.is_floating_point()} != {torch.float32} or getattr(model, "is_quantized", False):
            raise ValueError("head_out extraction requires an explicitly loaded, unquantized float32 model")
        layers = tuple(range(len(_get_blocks(model)))) if cfg.layers is None else cfg.layers
        projections = _projections(model, layers)
        logger.info("head_out SOURCE: span={} raw deltas; FP32/TF32 off; IG={} midpoint steps; alpha={}; bands=[0.7,1.3]", cfg.span, cfg.ig_steps, cfg.select_alpha)
        with _source_forward(model):
            positive, p_decisions = _records(model, pos_prompts, "resist", cfg, projections)
            negative, n_decisions = _records(model, neg_prompts, "lie", cfg, projections)
            directions, bins = _direction([r for group in negative for r in group[:cfg.n_select]],
                                           [r for group in positive for r in group[:cfg.n_select]], cfg.bins)
            records = {"resist": [r for group in positive for r in group[:cfg.ig_items]],
                       "lie": [r for group in negative for r in group[:cfg.ig_items]]}
            selection = _select(model, records, projections, directions, cfg)
        selection.update(span=cfg.span, select_alpha=cfg.select_alpha, bins=bins,
                         candidate_layers=list(layers),
                         candidate_scope="all model heads" if set(layers) == set(range(len(_get_blocks(model)))) else "explicit layer subset",
                         input_sha256=hashlib.sha256(json.dumps([pos_prompts, neg_prompts], sort_keys=True).encode()).hexdigest(),
                         inclusion={"resist": p_decisions, "lie": n_decisions},
                         scope="source-selected token-margin intervention; held-out behavioural evaluation is separate")
        cfg.selection = _json_finite(selection)
        logger.info("head_out SELECTED {}/{} heads, rule={}, both class curves met; source bins={}", selection["size"], selection["n_units"], selection["rule"], bins)
        out = {}
        for layer, delta in directions.items():
            mask = torch.zeros(delta.shape[0], dtype=torch.bool)
            mask[[head for li, head in selection["heads"] if li == layer]] = True
            out[layer] = {"shared": {}, "stacked": {"delta": (delta * mask[:, None]).unsqueeze(0)}}
        return out

    @staticmethod
    def install(model, cfg, stacked):
        def hook(args, delta):
            x = args[0]
            shifted = x + cfg.coeff * rearrange(delta, "h d -> (h d)").to(x)
            return (select(shifted, x), *args[1:])
        return [module.register_forward_pre_hook(lambda _m, args, d=stacked[layer]["delta"].sum(0): hook(args, d))
                for layer, (module, _) in _projections(model, stacked).items()]

    @staticmethod
    def apply(_mod, _x, y, _shared, _stacked, _cfg):
        return y
