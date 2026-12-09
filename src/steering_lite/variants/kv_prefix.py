"""Signed prefix tuning (https://arxiv.org/abs/2101.00190) for Qwen3.5.

Append learned post-RoPE keys and sign(C) * values to attention, not to the
real KV cache. Add beta = log(abs(C)) to the virtual logits. Softmax bounds
virtual attention mass; C=0 bypasses the prefix. Real token positions and
DeltaNet cache updates use the unmodified cache protocol.

PI/OpenAI.
"""

from contextlib import ExitStack
from copy import copy
from dataclasses import dataclass
from math import copysign, log

import torch
from jaxtyping import Float
from torch import Tensor

from ..config import register, register_config
from ..target import _get_blocks
from ..signed_distillation import SignedDistillation, SignedDistillationC


@register_config
@dataclass
class KVPrefixC(SignedDistillationC):
    method: str = "kv_prefix"
    slots: int = 8


def _attention(
    module,
    query: Float[Tensor, "b h s d"],
    key: Float[Tensor, "b g t d"],
    value: Float[Tensor, "b g t d"],
    attention_mask: Tensor | None,
    **kwargs,
):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    state, cfg = module._steering_prefix
    b, _, s, _ = query.shape
    t = key.shape[-2]
    if attention_mask is None:
        positions = torch.arange(t, device=query.device)
        allowed = positions[None, :] <= positions[t-s:, None]
        attention_mask = allowed[None, None]
    if attention_mask.dtype == torch.bool:
        attention_mask = torch.zeros_like(attention_mask, dtype=query.dtype).masked_fill(~attention_mask, -torch.inf)
    # Pad the stride for fused SDPA with an additive mask. Slice back to the actual keys.
    width = cfg.slots + t
    mask = query.new_full((*attention_mask.shape[:-1], (width + 7) // 8 * 8), log(abs(cfg.coeff)))
    mask[..., cfg.slots:width] = attention_mask
    prefix_k = state["key"].to(key).unsqueeze(0).expand(b, -1, -1, -1)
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


@dataclass
class _PrefixLease:
    stack: ExitStack

    def remove(self):
        self.stack.close()
