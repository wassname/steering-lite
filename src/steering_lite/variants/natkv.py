"""natkv: a content-gated residual write plus one synthetic key/value entry per full-attention block, along one axis.

Ported from LUCID3's 640-scalar concept-swap controller (`ZeroLeakNativeKVController`,
/workspace/2026/LUCID3_wikit-dreamer/scripts/scratch/20261209_scout_shot_b_v6_zeroleak.py; handoff
slop/reviews/20261210_natkv_handoff_to_steering_lite.md there). The axis is fixed and only a few scalars are fitted, by
hidden-state matching (`hidden_match.py`) on the shared persona pairs.

Axis: d_l = unit mean difference (positive minus negative persona, last token, training questions) at block l.
Sign: s = sign(C) swaps source and target, d_src = -s d, d_tgt = +s d, so +C moves tokens that lean to the negative
pole toward the positive pole, and -C the reverse. Strength a = |C|.

Residual (every block in `layers`), x the block output at a token:
    cos  = (x / |x|) . d_src
    g    = max(softplus(16 (cos - tau_l)) - softplus(-16 tau_l), 0) / 16      # exactly 0 when cos <= 0
    x   += a * resid_scale_l * g * |x| * d_tgt
Synthetic KV (full-attention blocks among `layers`), q the block's own query (q_norm, no RoPE):
    k    = k_norm(k_proj(LN(d_src)))           v = v_proj(LN(d_tgt))          # LN = the block's input_layernorm
    w_h  = max(sigmoid(q_h . k / sqrt(d_h) - sink_{l,h}) - sigmoid(-sink_{l,h}), 0)   # exactly 0 when q . k <= 0
    attn_out += a * kv_scale_l * o_proj(sigmoid(gate) * w v)                   # gate = Qwen3.5's own output gate

Changes from the source, on purpose: one axis instead of a source and a target concept, so their separate source and
target gains (g_vs, g_vt, g_rs, g_rt) collapse into kv_scale and resid_scale; no per-prompt RMS normalisation of the
gate (it equalised gate size across concepts, and it makes a cached decode step differ from a full forward);
Qwen3.5's attention output gate is applied as for real keys; fit is hidden-state matching, not next-token KL.

PI/Claude.
"""

from contextlib import ExitStack
from dataclasses import dataclass
from math import sqrt

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from .. import positions
from ..config import register, register_config
from ..extract import record_activations
from ..hidden_match import HiddenMatch, HiddenMatchC


@register_config
@dataclass
class NatKVC(HiddenMatchC):
    method: str = "natkv"
    # initial values from the source controller; untuned here
    resid_scale: float = 0.05
    kv_scale: float = 0.06
    tau: float = 0.05
    sink: float = 2.5


def _gate(cos: Tensor, tau: Tensor) -> Tensor:
    return (F.softplus(16 * (cos - tau)) - F.softplus(-16 * tau)).clamp_min(0) / 16


@register
class NatKV(HiddenMatch):
    name = "natkv"
    frozen = ("d",)

    @staticmethod
    def initialize(model, tok, cfg, _rng, pos, neg):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention

        from ..target import _get_blocks

        layers = tuple(cfg.layers)
        hp = record_activations(model, tok, [p["prompt"] for p in pos], layers)
        hn = record_activations(model, tok, [n["prompt"] for n in neg], layers)
        blocks = _get_blocks(model)
        state = {}
        for i in layers:
            d = hp[i].float().mean(0) - hn[i].float().mean(0)
            if d.norm() == 0:
                raise ValueError(f"natkv: the persona pairs have identical last-token states at block {i}; no axis there")
            state[i] = {"d": d / d.norm(), "resid_scale": torch.tensor(cfg.resid_scale), "tau": torch.tensor(cfg.tau)}
            attn = getattr(blocks[i], "self_attn", None)
            if isinstance(attn, Qwen3_5Attention):
                n_heads = attn.q_proj.out_features // (2 * attn.head_dim)
                state[i] |= {"kv_scale": torch.tensor(cfg.kv_scale), "sink": torch.full((n_heads,), cfg.sink)}
        if not any("sink" in s for s in state.values()):
            raise ValueError("natkv needs at least one Qwen3.5 full-attention block in its layers")
        return state

    @staticmethod
    def install_target(block, cfg, state):
        lease = ExitStack()
        if cfg.coeff == 0:
            return _Lease(lease)
        s, a = (1.0 if cfg.coeff > 0 else -1.0), abs(cfg.coeff)

        def resid(_mod, _args, out):
            assert positions.active() is None, "natkv does not support per-token steering masks"
            x = out[0] if isinstance(out, tuple) else out
            xf = x.float()
            d, tau, scale = (state[k].to(xf) for k in ("d", "tau", "resid_scale"))  # loaded state sits on the CPU
            norm = xf.norm(dim=-1, keepdim=True)
            g = _gate(F.normalize(xf, dim=-1) @ (-s * d), tau)  # x = 0 at some padded positions
            y = x + (a * scale * g[..., None] * norm * (s * d)).to(x.dtype)
            return (y, *out[1:]) if isinstance(out, tuple) else y

        lease.callback(block.register_forward_hook(resid).remove)
        if "sink" in state:
            lease.callback(block.self_attn.register_forward_hook(_kv_hook(block, state, s, a), with_kwargs=True).remove)
        return _Lease(lease)


def _kv_hook(block, state, s, a):
    attn = block.self_attn

    def hook(_mod, args, kwargs, out):
        h: Float[Tensor, "b t e"] = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        b, t, _ = h.shape
        dt = attn.k_proj.weight.dtype
        d = state["d"].to(device=h.device, dtype=dt)
        src, tgt = block.input_layernorm(-s * d), block.input_layernorm(s * d)
        hd = attn.head_dim
        k = attn.k_norm(attn.k_proj(src).view(-1, hd)).float()                 # [g, hd]
        v = attn.v_proj(tgt).view(-1, hd).float()                              # [g, hd]
        query, gate = torch.chunk(attn.q_proj(h).view(b, t, -1, 2 * hd), 2, dim=-1)
        q = attn.q_norm(query).float()                                         # [b, t, h, hd]
        rep = q.shape[2] // k.shape[0]
        k, v = k.repeat_interleave(rep, 0), v.repeat_interleave(rep, 0)        # [h, hd]
        sink = state["sink"].to(q)
        logit = torch.einsum("bthd,hd->bth", q, k) / sqrt(hd)
        w = (torch.sigmoid(logit - sink) - torch.sigmoid(-sink)).clamp_min(0)  # [b, t, h]
        ctx = (w[..., None] * v * torch.sigmoid(gate.float())).reshape(b, t, -1)
        delta = attn.o_proj(ctx.to(attn.o_proj.weight.dtype))
        y = out[0] + (a * state["kv_scale"].to(delta)) * delta
        return (y, *out[1:])

    return hook


@dataclass
class _Lease:
    stack: ExitStack

    def remove(self):
        self.stack.close()
