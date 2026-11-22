"""CAA write projected onto a seeded isotropic k-dimensional subspace.

QR of Gaussian draws gives Q; steer along Q(Qᵀv), normalized as in CAA.
Control for any projection, not a random direction independent of the contrast.
CAA: https://arxiv.org/abs/2312.06681 — PI/gpt-6.2-sol
"""
from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor

from ..config import register, register_config
from .mean_diff import MeanDiff, MeanDiffC
from .slow_proj import project, projected_mean_diff


@register_config
@dataclass
class RandProjC(MeanDiffC):
    method: str = "rand_proj"
    k: int = 16


def random_rows(layer: int, d: int, k: int, seed: int) -> Float[Tensor, "r d"]:
    generator = torch.Generator().manual_seed(seed * 10_000 + layer)
    return torch.randn(k, d, generator=generator, dtype=torch.float64)


@register
class RandProj:
    name = "rand_proj"

    @staticmethod
    def extract(pos_acts: dict[int, Float[Tensor, "n d"]], neg_acts: dict[int, Float[Tensor, "m d"]], cfg: RandProjC):
        return projected_mean_diff(pos_acts, neg_acts, cfg,
                                   lambda layer, v: project(v, random_rows(layer, v.numel(), cfg.k, cfg.seed), cfg.k))

    apply = staticmethod(MeanDiff.apply)
