"""Signed distillation: fit one adapter so that +-C reproduces the persona difference in a hidden state.

Same pairs, token and target as vjp_resid: the hidden state h at layer target_layer (default L-3) at the last token of
each persona pair. VJP linearises the source-to-target map; this trains an adapter instead. Per pair,
Delta = h_pos - h_neg, and the targets sit symmetrically around the unsteered state:

    h*(+-) = h_bare +- Delta / 2
    loss = (|h(bare; C=+1) - h*(+)|^2 + |h(bare; C=-1) - h*(-)|^2) / (2 * mean |Delta|^2)

No output probabilities are used. PI/OpenAI, PI/Claude.
"""

from dataclasses import dataclass, replace

import torch
from loguru import logger
from torch import Tensor

from .config import REGISTRY, SteeringConfig
from .vector import Vector


@dataclass
class SignedDistillationC(SteeringConfig):
    target_layer: int | None = None  # None: L - 3, as vjp_resid
    epochs: int = 3  # untuned
    learning_rate: float = 0.01  # untuned


@dataclass
class ReplayBatch:
    bare: dict[str, Tensor]
    valid: Tensor
    targets: tuple[Tensor, Tensor]  # target hidden states for C=+1 and C=-1, [b, d]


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


def _hidden(model, inputs, layer):
    """Hidden state after block `layer` at the last token (inputs are left-padded)."""
    return model(**inputs, use_cache=False, output_hidden_states=True, logits_to_keep=1).hidden_states[layer + 1][:, -1].float()


def target_layer(model, cfg):
    from .target import _get_blocks
    n = len(_get_blocks(model))
    layer = n - 3 if cfg.target_layer is None else cfg.target_layer
    if cfg.layers is not None and max(cfg.layers) >= layer:
        raise ValueError(f"steered layers {cfg.layers} must precede the target layer {layer}")
    return layer


@torch.no_grad()
def prepare_replay(model, tok, pos, neg, *, layer, batch_size, max_length):
    """pos/neg: {"prompt": persona pair text, "bare": the same text without the persona}."""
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
        inputs = [_replay_inputs(group, [[pad]] * len(group), pad, device) for group in ids]
        bare, p, n = (_hidden(model, x, layer) for x, _ in inputs)
        half = (p - n) / 2
        batches.append(ReplayBatch(inputs[0][0], inputs[0][1], ((bare + half).cpu(), (bare - half).cpu())))
    return batches


def _targets(batch):
    return tuple(t.to(batch.valid.device) for t in batch.targets)


def _err(student, target, scale):
    return (student - target).square().sum(-1).mean() / scale


@torch.no_grad()
def replay_metrics(model, vector, batches, layer, scale):
    """Squared error to the targets / mean |Delta|^2. Unsteered is 0.25 by construction."""
    sums, n = torch.zeros(3), 0
    for batch in batches:
        plus_t, minus_t = _targets(batch)
        bare = _hidden(model, batch.bare, layer)
        with vector(model, C=1.):
            plus = _hidden(model, batch.bare, layer)
        with vector(model, C=-1.):
            minus = _hidden(model, batch.bare, layer)
        k = len(bare)
        sums += k * torch.stack((_err(bare, plus_t, scale) + _err(bare, minus_t, scale), _err(plus, plus_t, scale) + _err(minus, minus_t, scale),
                                 _err(minus, plus_t, scale) + _err(plus, minus_t, scale))).cpu() / 2
        n += k
    return dict(zip(("bare_err", "signed_err", "swapped_err"), (sums / n).tolist(), strict=True))


def _backward_pair(model, vector, batch, layer, scale):
    total = 0.
    for sign, target in zip((1., -1.), _targets(batch), strict=True):
        with vector(model, C=sign):
            loss = _err(_hidden(model, batch.bare, layer), target, scale) / 2
        loss.backward()
        total += float(loss.detach())
    return total


def fit(model, cfg, batches, layer):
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
    scale = float(torch.cat([(p - m).square().sum(-1) for p, m in (b.targets for b in batches)]).mean())
    probe = batches[:4]
    logger.info("SHOULD: signed_err falls below bare_err (0.25) and stays below swapped_err. layer {} start {}",
                layer, replay_metrics(model, vector, probe, layer, scale))
    weights = tuple(float(len(batch.valid)) for batch in batches)
    for epoch in range(1, cfg.epochs + 1):
        loss_sum = 0.
        for i in torch.randperm(len(batches), generator=rng).tolist():
            optimizer.zero_grad(set_to_none=True)
            loss_sum += weights[i] * _backward_pair(model, vector, batches[i], layer, scale)
            optimizer.step()
        train_err = loss_sum / sum(weights)
        assert torch.isfinite(torch.tensor(train_err)), f"nonfinite loss at epoch {epoch}"
        logger.info("`{}` epoch {} steps {} train_err {:.4f}", cfg.method, epoch, epoch * len(batches), train_err)
    logger.info("`{}` end {}", cfg.method, replay_metrics(model, vector, probe, layer, scale))
    return Vector(cfg, {key: {name: t.detach() for name, t in layer.items()} for key, layer in state.items()},
                  {key: {} for key in state})


class SignedDistillation:
    extract_from_examples = True

    @staticmethod
    def extract(model, tok, pos, neg, cfg, *, batch_size, max_length):
        layer = target_layer(model, cfg)
        vector = fit(model, cfg, prepare_replay(model, tok, pos, neg, layer=layer, batch_size=batch_size, max_length=max_length), layer)
        return {key: {"shared": layer, "stacked": {}} for key, layer in vector.shared.items()}
