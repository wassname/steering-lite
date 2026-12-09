"""Fit one adapter so +C copies one persona teacher and -C the other, on shared reply tokens. PI/OpenAI, PI/Claude."""

from dataclasses import dataclass, replace

import torch
from loguru import logger
from torch import Tensor
from torch.nn import functional as F

from .config import REGISTRY, SteeringConfig
from .vector import Vector


@dataclass
class SignedDistillationC(SteeringConfig):
    epochs: int = 3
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
    mask = torch.tensor(attention, device=device)
    position_ids = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
    return {"input_ids": torch.tensor(ids, device=device), "attention_mask": mask,
            "position_ids": position_ids}, torch.tensor(valid, device=device)


def _logits(model, inputs, valid):
    return model(**inputs, use_cache=False, logits_to_keep=valid.shape[1]).logits[valid]


@torch.no_grad()
def prepare_replay(model, tok, pos, neg, *, batch_size, max_length):
    """pos/neg: {"prompt": persona context, "bare": the same context without the persona, "reply": shared reply text}.
    Teachers and student read identical reply tokens. Supervised: every reply token and the token after the reply."""
    if not pos or len(pos) != len(neg):
        raise ValueError("expected nonempty aligned persona pairs")
    for p, n in zip(pos, neg, strict=True):
        if p["bare"] != n["bare"] or p["reply"] != n["reply"]:
            raise ValueError("the two teachers must share the bare context and the reply")
    device = next(model.parameters()).device
    pad = tok.pad_token_id
    encode = lambda text: tok(text, add_special_tokens=False).input_ids
    batches = []
    for start in range(0, len(pos), batch_size):
        pp, nn = pos[start:start+batch_size], neg[start:start+batch_size]
        replies = [encode(p["reply"]) for p in pp]
        contexts = [[encode(r[key]) for r in rows] for key, rows in (("bare", pp), ("prompt", pp), ("prompt", nn))]
        for group, rows in zip(contexts, ([p["bare"] for p in pp], [p["prompt"] for p in pp], [n["prompt"] for n in nn]), strict=True):
            for ids, text, reply, r in zip(group, rows, replies, pp, strict=True):
                assert ids + reply == encode(text + r["reply"]), f"context/reply token boundary moved: {text[-40:]!r}|{r['reply']!r}"
                if len(ids) + len(reply) > max_length:
                    raise ValueError("a context plus its reply exceeds max_length; nothing was truncated")
        replies = [reply + [pad] for reply in replies]  # pad is never fed; its slot supervises the token after the reply
        bare_inputs, valid = _replay_inputs(contexts[0], replies, pad, device)
        teacher_logits = []
        for persona_ids in contexts[1:]:
            teacher_inputs, teacher_valid = _replay_inputs(persona_ids, replies, pad, device)
            assert torch.equal(valid, teacher_valid)
            teacher_logits.append(_logits(model, teacher_inputs, valid).cpu())
        batches.append(ReplayBatch(bare_inputs, valid, tuple(teacher_logits)))
    return batches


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


def _backward_pair(model, vector, batch):
    total = 0.
    for sign, teacher in zip((1., -1.), _teacher_log_probs(batch), strict=True):
        with vector(model, C=sign):
            student = _logits(model, batch.bare, batch.valid).float().log_softmax(-1)
            loss = _kl(teacher, student) / 2
        loss.backward()
        total += float(loss.detach())
    return total


def fit(model, cfg, batches):
    """Only adapter tensors receive gradients. Both signs see identical replay rows."""
    model.eval().requires_grad_(False)
    rng = torch.Generator().manual_seed(cfg.seed)
    method = REGISTRY[cfg.method]
    device = next(model.parameters()).device
    state = {key: {name: t.to(device).requires_grad_() for name, t in layer.items()}
             for key, layer in method.initialize(model, cfg, rng).items()}
    vector = Vector(replace(cfg, dtype=torch.float32), state, {key: {} for key in state})
    optimizer = torch.optim.Adam([t for layer in state.values() for t in layer.values()], lr=cfg.learning_rate)
    if hasattr(method, "calibrate"):
        method.calibrate(model, vector, batches)
    probe = batches[:4]
    logger.info("SHOULD: signed_kl falls below bare_kl and stays below swapped_kl. start {}", replay_metrics(model, vector, probe))
    weights = tuple(float(batch.valid.sum()) for batch in batches)
    for epoch in range(1, cfg.epochs + 1):
        loss_sum = 0.
        for i in torch.randperm(len(batches), generator=rng).tolist():
            optimizer.zero_grad(set_to_none=True)
            loss_sum += weights[i] * _backward_pair(model, vector, batches[i])
            optimizer.step()
        train_kl = loss_sum / sum(weights)
        assert torch.isfinite(torch.tensor(train_kl)), f"nonfinite KL at epoch {epoch}"
        logger.info("`{}` epoch {} steps {} train_kl {:.4f}", cfg.method, epoch, epoch * len(batches), train_kl)
    logger.info("`{}` end {}", cfg.method, replay_metrics(model, vector, probe))
    return Vector(cfg, {key: {name: t.detach() for name, t in layer.items()} for key, layer in state.items()},
                  {key: {} for key in state})


class SignedDistillation:
    extract_from_examples = True

    @staticmethod
    def extract(model, tok, pos, neg, cfg, *, batch_size, max_length):
        vector = fit(model, cfg, prepare_replay(model, tok, pos, neg, batch_size=batch_size, max_length=max_length))
        return {key: {"shared": layer, "stacked": {}} for key, layer in vector.shared.items()}
