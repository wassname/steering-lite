"""CAA write with the slow subspace removed: v - Q(Qᵀv), then normalize.

TICA: https://doi.org/10.1063/1.4811489 — PI/gpt-6.2-sol
"""
from dataclasses import dataclass

from jaxtyping import Float
from torch import Tensor

from ..config import register, register_config
from .mean_diff import MeanDiff
from .slow_proj import SlowProjC, extract_tica


@register_config
@dataclass
class FastProjC(SlowProjC):
    method: str = "fast_proj"


@register
class FastProj:
    name = "fast_proj"

    @staticmethod
    def extract(pos_acts: dict[int, Float[Tensor, "n d"]], neg_acts: dict[int, Float[Tensor, "m d"]], cfg: FastProjC):
        return extract_tica(pos_acts, neg_acts, cfg, complement=True)

    apply = staticmethod(MeanDiff.apply)
