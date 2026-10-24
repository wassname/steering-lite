r"""Attention-head output mean-difference steering. PI/OpenAI.

Refs: ITI (Li et al., 2023), https://arxiv.org/abs/2306.03341;
https://github.com/sauersml/honesty-heads.

At each selected layer, record the last real token's concatenated head outputs
at the input to the attention output projection (after any output gating/norm).
For head h, take the positive-minus-negative mean and optionally mask heads:

$$d_{lh} = m_{lh}(\mathbb{E}[o^+_{lh}] - \mathbb{E}[o^-_{lh}]),
\quad o_{lh} \leftarrow o_{lh} + \alpha d_{lh} / \|d_l\|_F.$$

Normalize once per layer, preserving relative head magnitudes; normalize=False
keeps the raw difference. Steering applies at every position, before o_proj
(full attention) or out_proj (Qwen3.5 DeltaNet). Q/K/V are not directly edited.
Heads may be chosen manually as (layer, head) pairs, with at least one head
per selected layer. Attribution/probe-based selection and the sources'
answer-span extraction are not implemented.
"""
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from einops import rearrange
from jaxtyping import Float
from torch import Tensor, nn

from ..config import SteeringConfig, register, register_config
from ..extract_linear import record_linear_inputs
from ..positions import select
from ..target import _get_blocks


@register_config
@dataclass
class HeadOutC(SteeringConfig):
    method: str = "head_out"
    heads: Sequence[Sequence[int]] | None = None
    normalize: bool = True

    def __post_init__(self):
        if self.target_submodule is not None:
            raise ValueError("head_out selects its own attention output projections")
        if self.heads is not None:
            self.heads = tuple(tuple(pair) for pair in self.heads)
            if not self.heads:
                raise ValueError("heads must contain at least one (layer, head) pair")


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


@register
class HeadOut:
    name = "head_out"
    extract_from_prompts = True
    cache_intervention = True

    @staticmethod
    def extract(model, tok, pos_prompts, neg_prompts, cfg, *, batch_size, max_length):
        layers = tuple(range(len(_get_blocks(model)))) if cfg.layers is None else cfg.layers
        projections = _projections(model, layers)
        if cfg.heads is not None:
            if {layer for layer, _ in cfg.heads} != set(layers):
                raise ValueError("heads must specify at least one head per selected layer and no other layers")
            for layer, head in cfg.heads:
                projection, head_dim = projections[layer]
                if not 0 <= head < projection.in_features // head_dim:
                    raise ValueError(f"layer {layer}: head {head} is out of range")
        modules = {str(layer): projection for layer, (projection, _) in projections.items()}
        pos, neg = [record_linear_inputs(model, tok, prompts, modules,
                                        batch_size=batch_size, max_length=max_length)
                    for prompts in (pos_prompts, neg_prompts)]
        out = {}
        for layer, (_, head_dim) in projections.items():
            delta = rearrange(pos[str(layer)].float().mean(0) - neg[str(layer)].float().mean(0),
                              "(h d) -> h d", d=head_dim)
            if cfg.heads is not None:
                mask = torch.zeros(delta.shape[0], dtype=torch.bool)
                mask[[head for li, head in cfg.heads if li == layer]] = True
                delta = delta * mask[:, None]
            if cfg.normalize:
                delta = delta / (delta.norm() + 1e-8)
            out[layer] = {"shared": {}, "stacked": {"delta": delta.unsqueeze(0)}}
        return out

    @staticmethod
    def install(model, cfg, stacked):
        def hook(_module, args, delta: Float[Tensor, "h d"]):
            x = args[0]
            shifted = x + cfg.coeff * rearrange(delta, "h d -> (h d)").to(x)
            return (select(shifted, x), *args[1:])

        return [projection.register_forward_pre_hook(
                    lambda module, args, delta=stacked[layer]["delta"].sum(0): hook(module, args, delta))
                for layer, (projection, _) in _projections(model, stacked).items()]

    @staticmethod
    def apply(_mod, _x, y, _shared, _stacked, _cfg):
        return y
