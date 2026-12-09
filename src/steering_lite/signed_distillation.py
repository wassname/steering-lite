"""Fit opposite adapters to persona teachers replaying the same bare reply tokens. PI/OpenAI."""

from dataclasses import dataclass, replace

import torch
from loguru import logger
from torch import Tensor
from torch.nn import functional as F

from .config import REGISTRY, SteeringConfig
from .target import find_targets
from .vector import Vector


@dataclass
class SignedDistillationC(SteeringConfig):
    epochs: int = 3
    rollout_tokens: int = 32
    learning_rate: float = 0.01


@dataclass
class ReplayBatch:
    bare: dict[str, Tensor]
    valid: Tensor
    teachers: tuple[Tensor, Tensor]


def _replay_inputs(contexts, continuations, pad, device):
    width = max(map(len, contexts))
    steps = max(map(len, continuations))
    ids, attention, valid = [], [], []
    for context, reply in zip(contexts, continuations, strict=True):
        left, right = width - len(context), steps - len(reply)
        ids.append([pad] * left + context + reply[:-1] + [pad] * right)
        attention.append([0] * left + [1] * (len(context) + len(reply) - 1) + [0] * right)
        valid.append([True] * len(reply) + [False] * right)
    return {"input_ids": torch.tensor(ids, device=device),
            "attention_mask": torch.tensor(attention, device=device)}, torch.tensor(valid, device=device)


def _logits(model, inputs, valid):
    return model(**inputs, use_cache=False, logits_to_keep=valid.shape[1]).logits[valid]


@torch.no_grad()
def prepare_replay(model, tok, pos, neg, *, batch_size, max_length, rollout_tokens, bare_targets=False):
    """pos/neg pair the rendered persona prompt with the identical rendered bare prompt."""
    if not pos or len(pos) != len(neg):
        raise ValueError("expected nonempty aligned persona pairs")
    if any(p["bare"] != n["bare"] for p, n in zip(pos, neg, strict=True)):
        raise ValueError("the two teachers must share the same bare prompt")
    device = next(model.parameters()).device
    pad = tok.pad_token_id
    eos_id = model.generation_config.eos_token_id
    eos = {eos_id} if isinstance(eos_id, int) else set(eos_id)
    batches, records = [], []
    for start in range(0, len(pos), batch_size):
        pp, nn = pos[start:start+batch_size], neg[start:start+batch_size]
        bare = [p["bare"] for p in pp]
        texts = ([p["prompt"] for p in pp], [n["prompt"] for n in nn])
        contexts = [tok(group, add_special_tokens=False).input_ids for group in (bare, *texts)]
        if max(len(ids) for group in contexts for ids in group) + rollout_tokens > max_length:
            raise ValueError("a rendered context plus its rollout exceeds max_length; nothing was truncated")
        encoded = tok(bare, padding=True, padding_side="left", add_special_tokens=False, return_tensors="pt").to(device)
        generated = model.generate(**encoded, max_new_tokens=rollout_tokens, do_sample=False, use_cache=True,
                                   temperature=None, top_p=None, top_k=None, pad_token_id=pad)
        width = encoded.input_ids.shape[1]
        assert torch.equal(generated[:, :width], encoded.input_ids)
        replies = [row[:next((i + 1 for i, token in enumerate(row) if token in eos), len(row))]
                   for row in generated[:, width:].tolist()]
        bare_inputs, valid = _replay_inputs(contexts[0], replies, pad, device)
        if bare_targets:
            bare_logits = _logits(model, bare_inputs, valid).cpu()
            teacher_logits = (bare_logits, bare_logits)
        else:
            teacher_logits = []
            for persona_ids in contexts[1:]:
                teacher_inputs, teacher_valid = _replay_inputs(persona_ids, replies, pad, device)
                assert torch.equal(valid, teacher_valid)
                teacher_logits.append(_logits(model, teacher_inputs, valid).cpu())
        batches.append(ReplayBatch(bare_inputs, valid, tuple(teacher_logits)))
        records.extend(dict(bare=b, positive=p, negative=n, reply_ids=y, reply=tok.decode(y))
                       for b, p, n, y in zip(bare, *texts, replies, strict=True))
    return batches, records


def _teacher_log_probs(batch):
    return tuple(t.to(batch.valid.device).float().log_softmax(-1) for t in batch.teachers)


def _kl(teacher, student):
    return F.kl_div(student, teacher, reduction="batchmean", log_target=True)


@torch.no_grad()
def replay_metrics(model, vector, batches):
    sums = torch.zeros(3)
    tokens = 0
    for batch in batches:
        pos, neg = _teacher_log_probs(batch)
        bare = _logits(model, batch.bare, batch.valid).float().log_softmax(-1)
        with vector(model, C=1.):
            plus = _logits(model, batch.bare, batch.valid).float().log_softmax(-1)
        with vector(model, C=-1.):
            minus = _logits(model, batch.bare, batch.valid).float().log_softmax(-1)
        n = len(bare)
        sums += n * torch.stack((_kl(pos, bare) + _kl(neg, bare), _kl(pos, plus) + _kl(neg, minus),
                                _kl(pos, minus) + _kl(neg, plus))).cpu() / 2
        tokens += n
    return dict(zip(("bare_kl", "signed_kl", "swapped_kl"), (sums / tokens).tolist(), strict=True))


def _backward_pair(model, vector, batch, weight):
    total = 0.
    for sign, teacher in zip((1., -1.), _teacher_log_probs(batch), strict=True):
        with vector(model, C=sign):
            student = _logits(model, batch.bare, batch.valid).float().log_softmax(-1)
            loss = _kl(teacher, student) / 2
        (weight * loss).backward()
        total += float(loss.detach())
    return total


def fit(model, cfg, batches, *, held=(), initial_layers=None, anchors=()):
    """Anchor batches add bare-target tokens without changing the replay order or step count."""
    model.eval().requires_grad_(False)
    rng = torch.Generator().manual_seed(cfg.seed)
    method = REGISTRY[cfg.method]
    if initial_layers is None:
        init = method.initialize(model, cfg, rng)
    else:
        full_init = method.initialize(model, replace(cfg, layers=initial_layers), rng)
        init = {name if cfg.target_submodule is not None else i: full_init[name if cfg.target_submodule is not None else i]
                for name, _, i in find_targets(model, cfg)}
    device = next(model.parameters()).device
    state = {key: {name: t.to(device).requires_grad_() for name, t in layer.items()}
             for key, layer in init.items()}
    vector = Vector(replace(cfg, dtype=torch.float32), state, {key: {} for key in state})
    optimizer = torch.optim.Adam([t for layer in state.values() for t in layer.values()], lr=cfg.learning_rate)
    if hasattr(method, "calibrate"):
        method.calibrate(model, vector, batches)
    weights = tuple(float(batch.valid.sum()) for batch in batches)
    anchor_tokens = sum(float(batch.valid.sum()) for batch in anchors)
    anchor_weight = anchor_tokens / sum(weights)
    history = [{"epoch": 0, **replay_metrics(model, vector, held)}] if held else []
    for epoch in range(1, cfg.epochs + 1):
        loss_sum, anchor_sum = 0., 0.
        for step, i in enumerate(torch.randperm(len(batches), generator=rng).tolist()):
            optimizer.zero_grad(set_to_none=True)
            loss_sum += weights[i] * _backward_pair(model, vector, batches[i], 1.)
            if anchors:
                anchor = anchors[(step + (epoch - 1) * len(batches)) % len(anchors)]
                anchor_sum += _backward_pair(model, vector, anchor, anchor_weight)
            optimizer.step()
        row = {"epoch": epoch, "steps": epoch * len(batches), "train_kl": loss_sum / sum(weights)}
        if anchors:
            row.update(anchor_kl=anchor_sum / len(batches), anchor_weight=anchor_weight)
        assert torch.isfinite(torch.tensor(row["train_kl"])), f"nonfinite KL at epoch {epoch}"
        if held:
            row.update(replay_metrics(model, vector, held))
        history.append(row)
        logger.info("`{}` `{}`", cfg.method, row)
    state = {key: {name: t.detach() for name, t in layer.items()} for key, layer in state.items()}
    return Vector(cfg, state, {key: {} for key in state}), history


class SignedDistillation:
    extract_from_examples = True

    @staticmethod
    def extract(model, tok, pos, neg, cfg, *, batch_size, max_length):
        batches, _ = prepare_replay(model, tok, pos, neg, batch_size=batch_size,
                                    max_length=max_length, rollout_tokens=cfg.rollout_tokens)
        vector, _ = fit(model, cfg, batches)
        return {key: {"shared": layer, "stacked": {}} for key, layer in vector.shared.items()}
