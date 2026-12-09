"""Signed rank-1 LoRA (https://arxiv.org/abs/2106.09685) for context distillation.

Write C * (x @ a) * b to a linear output without changing the base weights.
The same input-dependent write is trained with opposite signs for the two teachers.

PI/OpenAI.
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
class SignedLoRAC(SignedDistillationC):
    method: str = "signed_lora"
    target_submodule: str = r"self_attn\.o_proj"
    learning_rate: float = 0.003  # untuned


@register
class SignedLoRA(SignedDistillation):
    name = "signed_lora"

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
