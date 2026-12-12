"""Hidden-state matching: fit one adapter so that +-C reproduces the persona difference in a hidden state.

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
class HiddenMatchC(SteeringConfig):
    target_layer: int | None = None  # None: L - 3, as vjp_resid
    # set from held-out-question error on Qwen3.5-4B (journal 2026-12-10); kv_prefix was still improving at 8 epochs
    epochs: int = 8
    learning_rate: float = 0.01
    held_out: float = 0.2  # share of questions kept out of the fit and used for the per-epoch check; 0 fits on all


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


def split_by_question(pos, neg, share, seed):
    """Hold out whole questions. Pairs of one question share a bare text up to its reply cut, so the cuts are prefixes
    of each other; a question is the shortest such prefix."""
    roots, question = [], {}
    for text in sorted({p["bare"] for p in pos}, key=len):
        question[text] = next((r for r in roots if text.startswith(r)), text)
        if question[text] == text:
            roots.append(text)
    if share == 0:
        return (pos, neg), ([], []), len(roots), 0
    if len(roots) < 2:
        raise ValueError("need at least two questions to hold one out")
    order = torch.randperm(len(roots), generator=torch.Generator().manual_seed(seed)).tolist()
    held = {roots[i] for i in order[:max(1, round(share * len(roots)))]}
    is_held = [question[p["bare"]] in held for p in pos]
    pick = lambda rows, want: [r for r, h in zip(rows, is_held, strict=True) if h == want]
    return (pick(pos, False), pick(neg, False)), (pick(pos, True), pick(neg, True)), len(roots) - len(held), len(held)


def fit(model, cfg, batches, held, layer):
    """Only adapter tensors receive gradients. Both signs see identical rows. `held` batches are never trained on."""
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
    check = (lambda: replay_metrics(model, vector, held, layer, scale)) if held else dict  # held_out=0: no check data
    history = [{"epoch": 0, **check()}]
    logger.info("SHOULD: on held-out questions signed_err falls below bare_err and stays below swapped_err; train_err falls "
                "every epoch (ELSE the step is too large). layer {} `{}` {}", layer, cfg.method, history[0])
    weights = tuple(float(len(batch.valid)) for batch in batches)
    for epoch in range(1, cfg.epochs + 1):
        loss_sum = 0.
        for i in torch.randperm(len(batches), generator=rng).tolist():
            optimizer.zero_grad(set_to_none=True)
            loss_sum += weights[i] * _backward_pair(model, vector, batches[i], layer, scale)
            optimizer.step()
        row = {"epoch": epoch, "train_err": loss_sum / sum(weights), **check()}
        assert torch.isfinite(torch.tensor(row["train_err"])), f"nonfinite loss at epoch {epoch}"
        history.append(row)
        logger.info("`{}` {}", cfg.method, {k: round(v, 4) for k, v in row.items()})
    if hasattr(method, "after_fit"):
        method.after_fit(model, vector, batches)
    return Vector(cfg, {key: {name: t.detach() for name, t in layer.items()} for key, layer in state.items()},
                  {key: {} for key in state}), history


class HiddenMatch:
    extract_from_examples = True

    @staticmethod
    def extract(model, tok, pos, neg, cfg, *, batch_size, max_length):
        layer = target_layer(model, cfg)
        train, held, n_train, n_held = split_by_question(pos, neg, cfg.held_out, cfg.seed)
        logger.info("`{}` fits on {} questions ({} pairs), holds out {} questions ({} pairs)", cfg.method, n_train, len(train[0]), n_held, len(held[0]))
        replay = lambda rows: prepare_replay(model, tok, *rows, layer=layer, batch_size=batch_size, max_length=max_length)
        vector, _ = fit(model, cfg, replay(train), replay(held) if held[0] else [], layer)
        return {key: {"shared": layer, "stacked": {}} for key, layer in vector.shared.items()}
