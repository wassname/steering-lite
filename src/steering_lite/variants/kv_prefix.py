"""Signed prefix tuning (https://arxiv.org/abs/2101.00190) for Qwen3.5.

Append learned post-RoPE keys and sign(C) * values to attention, not to the
real KV cache. Add beta = beta_0 + log(abs(C)) to the virtual logits. Softmax bounds
virtual attention mass; C=0 bypasses the prefix. Real token positions and
DeltaNet cache updates use the unmodified cache protocol.

PI/OpenAI.
"""

from collections import defaultdict
from contextlib import ExitStack
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass
from math import copysign, log

import torch
from jaxtyping import Float
from loguru import logger
from torch import Tensor

from .. import positions
from ..config import register, register_config
from ..target import _get_blocks
from ..signed_distillation import SignedDistillation, SignedDistillationC


@register_config
@dataclass
class KVPrefixC(SignedDistillationC):
    method: str = "kv_prefix"
    slots: int = 8
    target_mass: float | None = None


_probe = ContextVar("prefix_attention_probe", default=None)


def _attention(
    module,
    query: Float[Tensor, "b h s d"],
    key: Float[Tensor, "b g t d"],
    value: Float[Tensor, "b g t d"],
    attention_mask: Tensor | None,
    **kwargs,
):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    assert positions.active() is None, "kv_prefix does not support per-token steering masks"
    state, cfg = module._steering_prefix
    b, _, s, _ = query.shape
    t = key.shape[-2]
    real_mask = attention_mask
    if real_mask is None:
        indices = torch.arange(t, device=query.device)
        real_mask = (indices[None, :] <= indices[t-s:, None])[None, None]
    if real_mask.dtype == torch.bool:
        real_mask = torch.zeros_like(real_mask, dtype=query.dtype).masked_fill(~real_mask, -torch.inf)
    prefix_k = state["key"].to(key).unsqueeze(0).expand(b, -1, -1, -1)
    beta = log(abs(cfg.coeff))
    if cfg.target_mass is not None:
        beta = state["beta0"].to(query)[None, :, None, None] + beta
    if (probe := _probe.get()) is not None:
        from transformers.integrations.sdpa_attention import repeat_kv

        def log_partition(keys, bias):
            logits = query.float() @ repeat_kv(keys, module.num_key_value_groups).float().transpose(-1, -2)
            return (logits * module.scaling + bias).logsumexp(dim=-1)

        log_odds = log_partition(prefix_k, beta) - log_partition(key, real_mask)
        if probe(module.layer_idx, log_odds):
            return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
    # Pad the stride for fused SDPA with an additive mask. Slice back to the actual keys.
    width = cfg.slots + t
    heads = query.shape[1] if cfg.target_mass is not None else real_mask.shape[1]
    mask = query.new_empty((real_mask.shape[0], heads, real_mask.shape[2], (width + 7) // 8 * 8))
    mask[..., :cfg.slots] = beta
    mask[..., cfg.slots:width] = real_mask
    prefix_v = (state["value"].to(value) * copysign(1, cfg.coeff)).unsqueeze(0).expand_as(prefix_k)
    return sdpa_attention_forward(
        module, query, torch.cat((prefix_k, key), dim=-2), torch.cat((prefix_v, value), dim=-2),
        mask[..., :width], **kwargs,
    )


@register
class KVPrefix(SignedDistillation):
    name = "kv_prefix"

    @staticmethod
    def initialize(model, cfg, rng):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention

        blocks = _get_blocks(model)
        full = tuple(i for i, block in enumerate(blocks) if isinstance(getattr(block, "self_attn", None), Qwen3_5Attention))
        cfg.layers = full if cfg.layers is None else cfg.layers
        if not cfg.layers or not set(cfg.layers) <= set(full) or cfg.slots < 1 or cfg.target_submodule is not None:
            raise ValueError("kv_prefix needs Qwen3.5 full-attention blocks and at least one slot")
        state = {}
        for i in cfg.layers:
            attn = blocks[i].self_attn
            shape = (attn.k_proj.out_features // attn.head_dim, cfg.slots, attn.head_dim)
            key = torch.randn(shape, generator=rng)
            state[i] = {"key": key, "value": torch.zeros_like(key)}
        return state

    @staticmethod
    def calibrate(model, vector, batches):
        cfg = vector.cfg
        if cfg.target_mass is None:
            return
        target_log_odds = log(cfg.target_mass / (1 - cfg.target_mass))
        for i, state in vector.shared.items():
            n_heads = _get_blocks(model)[i].self_attn.q_proj.out_features // (2 * state["key"].shape[-1])
            state["beta0"] = state["key"].new_zeros(n_heads)
        logs = _measure_prefix(model, vector, batches, C=1., unmodified=True)
        for i, positions in logs.items():
            odds = torch.cat(positions).nanmedian(dim=0).values
            beta = target_log_odds - odds
            vector.shared[i]["beta0"] = beta.to(vector.shared[i]["key"])
            logger.info("L{} median head mass on training replay: {:.4f} → {:.4f}; beta0 range {:.2f}..{:.2f}",
                        i, odds.sigmoid().median().item(), (odds + beta).sigmoid().median().item(),
                        beta.min().item(), beta.max().item())

    @staticmethod
    def install_target(block, cfg, state):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention

        lease = ExitStack()
        attn = block.self_attn
        if not isinstance(attn, Qwen3_5Attention) or attn.config._attn_implementation != "sdpa":
            raise ValueError("kv_prefix requires Qwen3.5 SDPA attention")
        if cfg.coeff == 0:
            return _PrefixLease(lease)
        ALL_ATTENTION_FUNCTIONS.register("steering_lite_kv_prefix", _attention)
        lease.callback(setattr, attn, "config", attn.config)
        lease.callback(delattr, attn, "_steering_prefix")
        attn.config = copy(attn.config)
        attn.config._attn_implementation = "steering_lite_kv_prefix"
        attn._steering_prefix = (state, cfg)
        return _PrefixLease(lease)


@torch.no_grad()
def _measure_prefix(model, vector, batches, *, C: float, unmodified=False):
    measurements = defaultdict(list)
    with vector(model, C=C):
        for batch in batches:
            def record(layer, log_odds):
                tail = log_odds.transpose(1, 2)[:, -batch.valid.shape[1]:]
                measurements[layer].append(tail.masked_fill(~batch.valid[..., None], torch.nan).flatten(0, 1).cpu())
                return unmodified

            token = _probe.set(record)
            try:
                model.model(**batch.bare, use_cache=False)
            finally:
                _probe.reset(token)
    return measurements


def prefix_mass(model, vector, batches, *, C: float):
    """Mean, median and head spread, split by reply position."""
    logs = _measure_prefix(model, vector, batches, C=C)
    rows = []
    for layer, samples in sorted(logs.items()):
        for lo, hi in ((0, 1), (1, 8), (8, 16), (16, 32)):
            values = torch.cat([a.reshape(*b.valid.shape, -1)[:, lo:hi].flatten(0, 1)
                                for a, b in zip(samples, batches, strict=True)]).sigmoid()
            values = values[~values[:, 0].isnan()]
            if len(values):
                heads = values.median(0).values
                rows.append(dict(layer=layer, start=lo, stop=hi, mean=float(values.mean()), median=float(values.median()),
                                 min_head_median=float(heads.min()), max_head_median=float(heads.max())))
    return rows


@dataclass
class _PrefixLease:
    stack: ExitStack

    def remove(self):
        self.stack.close()
