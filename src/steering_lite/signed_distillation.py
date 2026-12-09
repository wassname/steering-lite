"""Signed distillation: fit one adapter so that +-C reproduces the persona difference in next-token probabilities.

Reads the same persona pairs and the same token as mean_diff (the last token of each pair). Like mean_diff and VJP it
keeps only the pos - neg difference, applied symmetrically around the unsteered model:

    log p_target(+-) = log_softmax(log p_bare +- (log p_pos - log p_neg) / 2)

loss = KL(target+ || model(bare, +C=1)) + KL(target- || model(bare, C=-1)). PI/OpenAI, PI/Claude.
"""

from dataclasses import dataclass, replace

import torch
from loguru import logger
from torch import Tensor
from torch.nn import functional as F

from .config import REGISTRY, SteeringConfig
from .vector import Vector


@dataclass
class SignedDistillationC(SteeringConfig):
    epochs: int = 3  # untuned
    learning_rate: float = 0.01  # untuned


@dataclass
class ReplayBatch:
    bare: dict[str, Tensor]
    valid: Tensor
    targets: tuple[Tensor, Tensor]  # log-probs for C=+1 and C=-1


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
    """pos/neg: {"prompt": persona pair text, "bare": the same text without the persona}. One supervised position per pair:
    the next-token prediction after the last token."""
    if not pos or len(pos) != len(neg):
        raise ValueError("expected nonempty aligned persona pairs")
    if any(p["bare"] != n["bare"] for p, n in zip(pos, neg, strict=True)):
        raise ValueError("a pair must share its bare text")
    device = next(model.parameters()).device
    pad = tok.pad_token_id
    batches = []
    for start in range(0, len(pos), batch_size):
        texts = [[r[key] for r in rows[start:start+batch_size]] for key, rows in (("bare", pos), ("prompt", pos), ("prompt", neg))]
        ids = [tok(group, add_special_tokens=False).input_ids for group in texts]
        if max(len(row) for group in ids for row in group) > max_length:
            raise ValueError("a pair text exceeds max_length; nothing was truncated")
        inputs = [_replay_inputs(group, [[pad]] * len(group), pad, device) for group in ids]  # pad slot = next token, never fed
        valid = inputs[0][1]
        bare, p, n = (_logits(model, x, valid).float().log_softmax(-1) for x, _ in inputs)
        half = (p - n) / 2
        batches.append(ReplayBatch(inputs[0][0], valid, ((bare + half).log_softmax(-1).cpu(), (bare - half).log_softmax(-1).cpu())))
    return batches


def _targets(batch):
    return tuple(t.to(batch.valid.device) for t in batch.targets)


def _kl(target, student):
    return F.kl_div(student, target, reduction="batchmean", log_target=True)


@torch.no_grad()
def replay_metrics(model, vector, batches):
    sums = torch.zeros(3)
    tokens = 0
    for batch in batches:
        pos, neg = _targets(batch)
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
    for sign, target in zip((1., -1.), _targets(batch), strict=True):
        with vector(model, C=sign):
            student = _logits(model, batch.bare, batch.valid).float().log_softmax(-1)
            loss = _kl(target, student) / 2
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
