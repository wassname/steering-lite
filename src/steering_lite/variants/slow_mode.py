"""Write one or a few signed TICA directions, not a projection of CAA.

Rank by standardized pole separation along each unit write row. Add the
normalized sum of the selected signed rows. TICA: https://doi.org/10.1063/1.4811489
— PI/OpenAI
"""
from dataclasses import dataclass

import torch
from einops import einsum
from jaxtyping import Float, Int
from loguru import logger
from safetensors import safe_open
from torch import Tensor

from ..config import SteeringConfig, register, register_config
from .mean_diff import MeanDiff
from .slow_proj import write_rows


@register_config
@dataclass
class SlowModeC(SteeringConfig):
    method: str = "slow_mode"
    basis_path: str = ""
    n_modes: int = 1
    signed_modes: tuple[int, ...] = ()  # One-based signed IDs for a frozen external selection.


def geometry_scores(
    pos: Float[Tensor, "n d"], neg: Float[Tensor, "m d"], rows: Float[Tensor, "r d"],
) -> Float[Tensor, "r"]:
    p = einsum(pos.to(rows), rows, "n d, r d -> n r")
    n = einsum(neg.to(rows), rows, "m d, r d -> m r")
    scale = ((p.var(0) + n.var(0)) / 2).sqrt()
    assert torch.isfinite(scale).all() and (scale > 0).all(), "training pole projections need nonzero variance"
    return (p.mean(0) - n.mean(0)) / scale


def signed_write(rows: Float[Tensor, "r d"], signed_modes: Int[Tensor, "k"]) -> Float[Tensor, "d"]:
    indices = signed_modes.abs() - 1
    assert len(indices) == len(indices.unique()) and ((0 <= indices) & (indices < len(rows))).all(), signed_modes
    write = (rows[indices] * signed_modes.sign()[:, None]).sum(0)
    assert torch.isfinite(write).all() and write.norm() > 0, "selected modes cancel or are invalid"
    return write / write.norm()


@register
class SlowMode:
    name = "slow_mode"

    @staticmethod
    def extract(pos_acts: dict[int, Float[Tensor, "n d"]], neg_acts: dict[int, Float[Tensor, "m d"]], cfg: SlowModeC):
        assert cfg.target == "residual" and cfg.target_submodule is None, "TICA writes target block outputs"
        assert pos_acts.keys() == neg_acts.keys() and len(pos_acts) == 1, "select modes at exactly one write block"
        layer, = pos_acts
        with safe_open(cfg.basis_path, framework="pt", device="cpu") as file:
            rows = write_rows(file, layer).to(device=pos_acts[layer].device, dtype=torch.float64)
        assert 0 < cfg.n_modes <= len(rows), cfg.n_modes
        if cfg.signed_modes:
            assert len(cfg.signed_modes) == cfg.n_modes, cfg.signed_modes
            selected = torch.tensor(cfg.signed_modes, device=rows.device)
        else:
            scores = geometry_scores(pos_acts[layer], neg_acts[layer], rows)
            assert torch.isfinite(scores).all(), scores
            indices = torch.argsort(scores.abs(), descending=True, stable=True)[:cfg.n_modes]
            assert (scores[indices] != 0).all(), "a selected mode has no orientation on training data"
            selected = (indices + 1) * scores[indices].sign().long()
            logger.info("slow_mode block={} standardized_separation={}", layer, scores.tolist())
        logger.info("slow_mode block={} signed_modes_one_based={}", layer, selected.tolist())
        write = signed_write(rows, selected).float()
        return {layer: {"shared": {}, "stacked": {"v": write.unsqueeze(0)}}}

    apply = staticmethod(MeanDiff.apply)
