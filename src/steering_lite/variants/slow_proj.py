"""Project the CAA mean difference onto the residual-space span of k TICA writes.

Use QR, since unit TICA write rows need not be orthogonal after unwhitening.
For orthonormal columns Q spanning those rows, steer along Q(Qᵀv), then
normalize as in CAA. TICA: https://doi.org/10.1063/1.4811489
CAA: https://arxiv.org/abs/2312.06681 — PI/gpt-6.2-sol
"""
from dataclasses import dataclass

import torch
from einops import einsum
from jaxtyping import Float
from safetensors import safe_open
from torch import Tensor

from ..config import register, register_config
from .mean_diff import MeanDiff, MeanDiffC


@register_config
@dataclass
class SlowProjC(MeanDiffC):
    method: str = "slow_proj"
    k: int = 16
    basis_path: str = ""


def project(v: Float[Tensor, "d"], rows: Float[Tensor, "r d"], k: int) -> Float[Tensor, "d"]:
    assert 0 < k <= min(rows.shape) and rows.shape[1] == v.numel(), (k, rows.shape, v.shape)
    q, r = torch.linalg.qr(rows[:k].to(device=v.device, dtype=torch.float64).T)
    diagonal = r.diag().abs()
    assert diagonal.min() > 1e-8 * diagonal.max(), "requested projection basis has deficient rank"
    coords = einsum(q, v.double(), "d r, d -> r")
    return einsum(q, coords, "d r, r -> d").to(v)


def write_rows(file, layer: int) -> Float[Tensor, "r d"]:
    rows = file.get_tensor(f"layer_{layer:02d}.write_unit_rows")
    torch.testing.assert_close(rows.norm(dim=1), torch.ones_like(rows[:, 0]), rtol=1e-4, atol=1e-5)
    return rows


def projected_mean_diff(pos_acts, neg_acts, cfg, transform):
    base = MeanDiff.extract(pos_acts, neg_acts, MeanDiffC(normalize=False))
    for layer, state in base.items():
        v = transform(layer, state["stacked"]["v"][0])
        assert torch.isfinite(v).all() and v.norm() > 0, f"invalid projected contrast at block {layer}"
        state["stacked"]["v"] = (v / v.norm() if cfg.normalize else v).unsqueeze(0)
    return base


def extract_tica(pos_acts, neg_acts, cfg, *, complement: bool):
    assert cfg.target == "residual" and cfg.target_submodule is None, "TICA writes target block outputs"
    with safe_open(cfg.basis_path, framework="pt", device="cpu") as file:
        def transform(layer, v):
            slow = project(v, write_rows(file, layer), cfg.k)
            return v - slow if complement else slow
        return projected_mean_diff(pos_acts, neg_acts, cfg, transform)


@register
class SlowProj:
    name = "slow_proj"

    @staticmethod
    def extract(pos_acts: dict[int, Float[Tensor, "n d"]], neg_acts: dict[int, Float[Tensor, "m d"]], cfg: SlowProjC):
        return extract_tica(pos_acts, neg_acts, cfg, complement=False)

    apply = staticmethod(MeanDiff.apply)
