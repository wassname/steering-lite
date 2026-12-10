"""Rank-1 LoRA (https://arxiv.org/abs/2106.09685) on each block's attention output projection.

    y = W x + C * (x @ a) * b

W is the frozen projection that writes the token mixer's output to the residual stream: `self_attn.o_proj` on
full-attention blocks, `linear_attn.out_proj` on Qwen3.5 linear-attention blocks. a (read) and b (write) are fitted by
hidden-state matching (signed_distillation.py). Unlike a steering vector, the amount written depends on the token.
The write form follows wassname's contrastive weight steering (cwsteer); the fit does not.

PI/OpenAI, PI/Claude.
"""

from dataclasses import dataclass

import torch
from einops import einsum
from jaxtyping import Float
from torch import Tensor

from ..config import register, register_config
from ..signed_distillation import SignedDistillation, SignedDistillationC
from ..target import find_targets


@register_config
@dataclass
class Lora1AttnOutC(SignedDistillationC):
    method: str = "lora1_attn_out"
    target_submodule: str = r"self_attn\.o_proj|linear_attn\.out_proj"
    learning_rate: float = 0.0003  # 3e-3 made the training error rise (journal 2026-12-10)


@register
class Lora1AttnOut(SignedDistillation):
    name = "lora1_attn_out"

    @staticmethod
    def initialize(model, cfg, rng):
        return {
            name: {"a": torch.randn(mod.in_features, generator=rng) / mod.in_features**0.5,
                   "b": torch.zeros(mod.out_features)}
            for name, mod, _ in find_targets(model, cfg)
        }

    @staticmethod
    def apply(_mod, x: Float[Tensor, "b s i"], y: Float[Tensor, "b s o"], shared, _stacked, cfg):
        read = einsum(x, shared["a"].to(x), "b s i, i -> b s")
        return y + cfg.coeff * einsum(read, shared["b"].to(y), "b s, o -> b s o")
