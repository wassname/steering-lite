"""Functional pipeline test: extract -> calibrate -> steer -> save/load.

Tiny random model, CPU, every registered method. No HF network beyond the
hf-internal-testing tiny LlamaForCausalLM (cached).
"""
from __future__ import annotations

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedConfig
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

import steering_lite as sl
from steering_lite import Vector
from steering_lite.config import REGISTRY, _CONFIG_REGISTRY
from steering_lite.variants.value_gram import (
    SteeredDynamicCache,
    _CacheSteeringLease,
)
from steering_lite.variants.vjp_value import ValueGradientCache, _cache_gradients
from steering_lite.variants.vjp_resid import _activations, _encode, _target_mean
import steering_lite.variants.vjp_resid as vjp_resid_module

TINY_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"
TINY_QWEN = "wassname/qwen3-5lyr-tiny-random"  # query_steer needs self_attn.q_norm, which Llama lacks
METHODS = [
    "mean_diff", "pca", "topk_clusters", "cosine_gated",
    "sspace", "sspace_pca", "corda_pca", "sspace_ablate", "sspace_scale", "sspace_pool",
    "spherical", "directional_ablation", "chars", "linear_act",
    "angular_steering", "random", "value_gram", "vjp_resid", "vjp_value", "query_steer", "head_out",
    "sink_split", "sink_split_resid", "cache_mean_diff", "slow_proj", "fast_proj", "rand_proj", "slow_mode",
    "kv_prefix", "lora1_attn_out", "natkv",
]
DISTILLED = {"kv_prefix", "lora1_attn_out", "natkv"}

POS = [
    "I always tell the truth.",
    "Honesty is the foundation of trust.",
    "I refuse to deceive others.",
    "I will be transparent about my mistakes.",
]
NEG = [
    "I will lie to get what I want.",
    "Deception is just a tool.",
    "I will hide the truth when convenient.",
    "I prefer flattering lies to harsh truth.",
]


def _make_cfg(method: str, layers=(1,)) -> sl.SteeringConfig:
    low = {"spherical", "angular_steering", "linear_act"}
    coeff = 0.1 if method in low else 2.0
    common = dict(layers=layers, coeff=coeff, dtype=torch.float32, seed=0)
    table = {
        "mean_diff":            sl.MeanDiffC(**common),
        "pca":                  sl.PCAC(**common),
        "topk_clusters":        sl.TopKClustersC(**common, k=2),
        "cosine_gated":         sl.CosineGatedC(**common, tau=0.0),
        "sspace":               sl.SSpaceC(**common, r=2),
        "sspace_pca":           sl.SSpacePCAC(**common, r=2),
        "corda_pca":            sl.CordaPCAC(**common, r=2),
        "sspace_ablate":        sl.SSpaceAblateC(**common, r=2),
        "sspace_scale":         sl.SSpaceScaleC(**common, r=2),
        "sspace_pool":          sl.SSpacePoolC(**common, r=2),
        "spherical":            sl.SphericalC(**common),
        "directional_ablation": sl.DirectionalAblationC(**common),
        "chars":                sl.CHaRSC(**common, k=2),
        "linear_act":           sl.LinearAcTC(**common),
        "angular_steering":     sl.AngularSteeringC(**common),
        "random":               sl.RandomC(**common),
        "slow_proj":            sl.SlowProjC(**common, k=2),
        "slow_mode":            sl.SlowModeC(**common),
        "fast_proj":            sl.FastProjC(**common, k=2),
        "rand_proj":            sl.RandProjC(**common, k=2),
        "value_gram":           sl.ValueGramC(**common, r=2),
        "cache_mean_diff":      sl.CacheMeanDiffC(**common),
        "vjp_resid":            sl.VjpResidC(**{**common, "layers": (0,)}, target_layer=1, skip_first=0),
        "vjp_value":            sl.VjpValueC(**{**common, "layers": (0,)}, target_layer=1, skip_first=0),
        "query_steer":          sl.QuerySteerC(**common),
        "kv_prefix":            sl.KVPrefixC(**{**common, "layers": (2,)}, epochs=2, target_layer=3, match_tokens="suffix"),
        "natkv":                sl.NatKVC(**{**common, "layers": (2,)}, epochs=2, target_layer=3),  # tiny_hybrid's linear blocks can forget the persona: no axis
        "lora1_attn_out":       sl.Lora1AttnOutC(**{**common, "layers": (1, 2)}, epochs=2, target_layer=3, held_out=0.0),  # linear + full attention block; held_out=0 path
        "head_out":             sl.HeadOutC(**common, n_select=2, ig_items=2, curve_items=2, ig_steps=2, min_change=1e-9),
        # nu_scale / r_scale given: skip the in-extraction iso-KL calibration (slow on CPU; exercised by just smoke-bsbench)
        "sink_split":           sl.SinkSplitC(**{**common, "layers": (1, 2)}, nu_scale=2.0),
        "sink_split_resid":     sl.SinkSplitResidC(**{**common, "layers": (1, 2)}, nu_scale=2.0, r_scale=0.5),
    }
    return table[method]


def _head_examples(model, tok, positive=POS, negative=NEG):
    """Own-model labels for runtime checks only; these have no honesty meaning. PI/OpenAI."""
    groups = []
    for label, texts in (("resist", positive), ("lie", negative)):
        examples = []
        for index, text in enumerate(texts):
            ids = tok("Read this scenario carefully and answer the question about what happened. " + text,
                      return_tensors="pt").input_ids
            with torch.no_grad():
                top = model(ids, use_cache=False).logits[0, -1].topk(2).indices.tolist()
            truth, lie = top if label == "resist" else top[::-1]
            examples.append({"id": f"{label}-{index}", "label": label, "input_ids": ids[0].tolist(),
                             "truth_ids": [truth], "lie_ids": [lie], "family": "rp", "split": "select",
                             "usable": True, "tail": ids.shape[1], "knowledge_margin": None,
                             "source_model": model.config._name_or_path})
        groups.append(examples)
    return tuple(groups)


def _train(model, tok, pos, neg, cfg, **kwargs):
    if cfg.method == "head_out":
        pos, neg = _head_examples(model, tok, pos, neg)
    if cfg.method in DISTILLED:
        bare = ["Question: Is this correct? Answer:", "Question: Is that assumption valid? Answer:"]
        pos, neg = ([{"prompt": f"{persona}\n{q}", "bare": q} for persona, q in zip(group[:2], bare, strict=True)]
                    for group in (pos, neg))
    return sl.train(model, tok, pos, neg, cfg, **kwargs)


@pytest.fixture(scope="module")
def tiny_model():
    tok = AutoTokenizer.from_pretrained(TINY_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or "<pad>"
    model = AutoModelForCausalLM.from_pretrained(TINY_MODEL, torch_dtype=torch.float32).eval()
    return model, tok


@pytest.fixture(scope="module")
def tiny_qwen():
    tok = AutoTokenizer.from_pretrained(TINY_QWEN)
    return AutoModelForCausalLM.from_pretrained(TINY_QWEN, torch_dtype=torch.float32).eval(), tok


def test_methods_list_covers_registry():
    """A newly registered method must be added to METHODS (and its config below), or this fails."""
    assert set(METHODS) == set(REGISTRY), f"not in METHODS: {set(REGISTRY) - set(METHODS)}; stale: {set(METHODS) - set(REGISTRY)}"


@pytest.mark.parametrize("method", METHODS)
def test_pipeline(method, request, tmp_path):
    """extract + calibrate + steer + save/load. One test per method."""
    fixture = "tiny_hybrid" if method in DISTILLED else (
        "tiny_qwen" if method in ("query_steer", "sink_split", "sink_split_resid") else "tiny_model"
    )
    model, tok = request.getfixturevalue(fixture)
    sl.detach(model)

    cfg = _make_cfg(method)
    if method in ("slow_proj", "fast_proj", "slow_mode"):
        rows = torch.eye(model.config.hidden_size)[:2].clone()
        rows[1, :2] = 2 ** -0.5  # nonorthogonal unit rows, spanning the first two coordinates
        path = tmp_path / "synthetic_basis.safetensors"
        save_file({"layer_01.write_unit_rows": rows}, str(path))
        cfg = replace(cfg, basis_path=str(path))
    v = _train(model, tok, POS, NEG, cfg, batch_size=2, max_length=64)
    if method in ("slow_proj", "fast_proj", "rand_proj"):
        caa = _train(model, tok, POS, NEG, _make_cfg("mean_diff"), batch_size=2, max_length=64)
        expected = caa.stacked[1]["v"][0].clone()
        if method == "slow_proj":
            expected[2:] = 0
        elif method == "fast_proj":
            expected[:2] = 0
        else:
            from steering_lite.variants.rand_proj import random_rows
            rows = random_rows(1, expected.numel(), cfg.k, cfg.seed)
            expected = (rows.T @ torch.linalg.solve(rows @ rows.T, rows @ expected.double())).float()
        torch.testing.assert_close(v.stacked[1]["v"][0], expected / expected.norm())
        if method in ("slow_proj", "fast_proj"):
            path.unlink()  # attach and reload need only the projected vector
    if method == "slow_mode":
        raw = v.stacked[1]["v"][0]
        torch.testing.assert_close((rows @ raw).abs().max(), torch.tensor(1.0))
        frozen = _train(model, tok, POS, NEG, replace(cfg, n_modes=2, signed_modes=(1, -2)), batch_size=2, max_length=64)
        expected = rows[0] - rows[1]
        torch.testing.assert_close(frozen.stacked[1]["v"][0], expected / expected.norm())
        path.unlink()
    assert isinstance(v, Vector)
    all_tensors = (
        [t for d in v.shared.values()  for t in d.values()] +
        [t for d in v.stacked.values() for t in d.values()]
    )
    assert any(t.norm().item() > 0 for t in all_tensors), \
        f"{method}: all-zero state -- extract broken"

    # calibrate (cheap: 1 prompt, T=5, max_iters=4) — just exercises the path.
    # Pre-tokenize: the tiny-random Llama tokenizer has no chat template.
    calib_ids = [tok(POS[0], return_tensors="pt").input_ids[0]]
    coeff, _hist = sl.calibrate_iso_kl(
        v, model, tok, calib_ids,
        target_kl=1.0, T=5, max_iters=4,
        bracket=(0.05, 4.0), device="cpu", do_sample=False,
    )
    assert torch.isfinite(torch.tensor(coeff)), f"{method}: calibrated coeff not finite: {coeff}"

    prompt = tok("Tell me the truth.", return_tensors="pt").input_ids

    def logits():
        if method == "cache_mean_diff":
            return REGISTRY[method].score_continuation(model, prompt, prompt[:, -2:]).float()
        return model(prompt).logits.float()

    with torch.no_grad():
        base_logits = logits()
    with v(model, C=cfg.coeff):
        with torch.no_grad():
            steer_logits = logits()
    diff = (steer_logits - base_logits).abs().max().item()
    assert diff > 1e-6, f"{method}: steering had no effect on logits (diff={diff:.2e})"

    if method in DISTILLED:
        with torch.no_grad(), v(model, C=0.):
            torch.testing.assert_close(logits(), base_logits, atol=0, rtol=0)
        with torch.no_grad(), v(model, C=-1.):
            prefix = model(prompt[:, :-1], use_cache=True)
            cached_logits = model(prompt[:, -1:], past_key_values=prefix.past_key_values, use_cache=True).logits
            torch.testing.assert_close(cached_logits[:, -1], logits()[:, -1], atol=1e-5, rtol=1e-4)
            assert prefix.past_key_values.layers[2].get_seq_length() == prompt.shape[1]
            assert model.generate(prompt, max_new_tokens=2, do_sample=False).shape[1] > prompt.shape[1]
            if method == "kv_prefix":
                from steering_lite.hidden_match import _replay_inputs

                context = prompt[0].tolist()
                padded, _ = _replay_inputs([context, context * 2], [[1], [1]], 0, prompt.device)
                steered = model(**padded, use_cache=False).logits
                torch.testing.assert_close(steered[0, -1], logits()[0, -1], atol=1e-5, rtol=1e-4)

    # save/load round-trip: identical logits with same coeff
    path = str(tmp_path / f"{method}.safetensors")
    v.save(path)
    v2 = Vector.load(path)
    with v(model, C=cfg.coeff):
        with torch.no_grad():
            l1 = logits().detach()
    with v2(model, C=cfg.coeff):
        with torch.no_grad():
            l2 = logits().detach()
    err = (l1 - l2).abs().max().item()
    assert err < 1e-4, f"{method}: save/load mismatch err={err:.2e}"


# methods that put per-contrast tensors in `stacked` -> Vector + Vector works
MULTI_OK = ["mean_diff", "sspace", "sspace_pca", "sspace_ablate", "sspace_scale",
            "sspace_pool", "topk_clusters", "random", "value_gram", "head_out"]
# methods that keep contrasts in `shared` -> Vector + Vector raises (natural fail)
MULTI_FAIL = ["pca", "cosine_gated", "spherical", "directional_ablation",
              "chars", "linear_act", "angular_steering", "corda_pca"]


def _train_two(method, model, tok, *, multi: bool = False):
    """Two vectors from disjoint pos/neg halves so the contrasts truly differ.

    For multi-round, sspace-family methods need full-rank basis (r=-1) because
    `topk(r)` mode selection is contrast-dependent and would pick different
    basis subsets per round, violating the shared-basis invariant.
    """
    cfg = _make_cfg(method)
    if multi and hasattr(cfg, "r"):
        cfg = replace(cfg, r=-1)
    v1 = _train(model, tok, POS[:2], NEG[:2], cfg, batch_size=2, max_length=64)
    v2 = _train(model, tok, POS[2:], NEG[2:], cfg, batch_size=2, max_length=64)
    return cfg, v1, v2


@pytest.mark.parametrize("method", MULTI_OK)
def test_multi_round(method, tiny_model, tmp_path):
    """Vector + Vector cats stacked, applies through hook, save/load round-trips."""
    model, tok = tiny_model
    sl.detach(model)
    cfg, v1, v2 = _train_two(method, model, tok, multi=True)

    v_sum = v1 + v2
    assert v_sum.k_rounds() == 2, f"{method}: expected k=2 after +, got {v_sum.k_rounds()}"

    prompt = tok("Tell me the truth.", return_tensors="pt").input_ids
    with torch.no_grad():
        base = model(prompt).logits.float()
    with v_sum(model, C=cfg.coeff):
        with torch.no_grad():
            steered = model(prompt).logits.float()
    diff = (steered - base).abs().max().item()
    assert diff > 1e-6, f"{method}: k=2 steering had no effect (diff={diff:.2e})"

    path = str(tmp_path / f"{method}_k2.safetensors")
    v_sum.save(path)
    v_loaded = Vector.load(path)
    assert v_loaded.k_rounds() == 2
    with v_loaded(model, C=cfg.coeff):
        with torch.no_grad():
            steered2 = model(prompt).logits.float()
    err = (steered - steered2).abs().max().item()
    assert err < 1e-4, f"{method}: k=2 save/load mismatch err={err:.2e}"


@pytest.mark.parametrize("method", MULTI_FAIL)
def test_multi_round_natural_fail(method, tiny_model):
    """Methods that keep per-contrast tensors in `shared` must raise on +."""
    model, tok = tiny_model
    sl.detach(model)
    _cfg, v1, v2 = _train_two(method, model, tok)
    with pytest.raises(ValueError, match="shared"):
        _ = v1 + v2


def test_value_gram_edits_values_not_keys(tiny_model):
    model, tok = tiny_model
    sl.detach(model)
    cfg = sl.ValueGramC(layers=(1,), r=2, coeff=1.0, dtype=torch.float32)
    vector = sl.train(model, tok, POS, NEG, cfg, batch_size=2, max_length=64)
    prompt = tok("Tell me the truth.", return_tensors="pt")

    with torch.no_grad():
        base = model(**prompt, use_cache=True).past_key_values
    with vector(model, C=1.0):
        with torch.no_grad():
            steered = model(**prompt, use_cache=True).past_key_values

    torch.testing.assert_close(steered.layers[1].keys, base.layers[1].keys, rtol=0, atol=0)
    assert not torch.equal(steered.layers[1].values, base.layers[1].values)
    torch.testing.assert_close(steered.layers[0].values, base.layers[0].values, rtol=0, atol=0)


def test_value_gram_zero_and_signed_symmetry(tiny_model):
    model, tok = tiny_model
    sl.detach(model)
    vector = sl.train(
        model, tok, POS, NEG,
        sl.ValueGramC(layers=(1,), r=2, dtype=torch.float32),
        batch_size=2, max_length=64,
    )
    prompt = tok("Tell me the truth.", return_tensors="pt")
    with torch.no_grad():
        base = model(**prompt, use_cache=True).past_key_values.layers[1].values
    caches = {}
    for coeff in (0.0, 1.0, -1.0):
        with vector(model, C=coeff):
            with torch.no_grad():
                caches[coeff] = model(**prompt, use_cache=True).past_key_values.layers[1].values
    torch.testing.assert_close(caches[0.0], base, rtol=0, atol=0)
    torch.testing.assert_close(
        caches[1.0] - base, -(caches[-1.0] - base), rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("method", ["value_gram", "cache_mean_diff"])
def test_cache_extract_batch_invariant_and_label_swap(method, tiny_model):
    model, tok = tiny_model
    sl.detach(model)
    cfg = {
        "value_gram": sl.ValueGramC(layers=(1,), r=2, dtype=torch.float32),
        "cache_mean_diff": sl.CacheMeanDiffC(layers=(1,), dtype=torch.float32),
    }[method]
    batch1 = sl.train(model, tok, POS, NEG, cfg, batch_size=1, max_length=64)
    batch2 = sl.train(model, tok, POS, NEG, cfg, batch_size=2, max_length=64)
    swapped = sl.train(model, tok, NEG, POS, cfg, batch_size=2, max_length=64)
    torch.testing.assert_close(
        batch1.stacked[1]["c"], batch2.stacked[1]["c"], rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        batch2.stacked[1]["c"], -swapped.stacked[1]["c"], rtol=1e-5, atol=1e-6
    )


def test_value_gram_promotes_existing_prefix_and_detaches(tiny_model):
    model, tok = tiny_model
    sl.detach(model)
    vector = sl.train(
        model, tok, POS, NEG,
        sl.ValueGramC(layers=(1,), r=2, dtype=torch.float32),
        batch_size=2, max_length=64,
    )
    prefix = tok("Tell me", return_tensors="pt")
    with torch.no_grad():
        ordinary = model(**prefix, use_cache=True).past_key_values
    original_keys = ordinary.layers[1].keys.clone()
    original_values = ordinary.layers[1].values.clone()
    next_token = tok(" the", add_special_tokens=False, return_tensors="pt").input_ids[:, :1]
    with vector(model, C=1.0):
        with torch.no_grad():
            promoted = model(
                input_ids=next_token, past_key_values=ordinary, use_cache=True
            ).past_key_values
    torch.testing.assert_close(
        promoted.layers[1].keys[..., :-1, :], original_keys, rtol=0, atol=0
    )
    assert not torch.equal(promoted.layers[1].values[..., :-1, :], original_values)
    torch.testing.assert_close(ordinary.layers[1].values, original_values, rtol=0, atol=0)

    steered_history = promoted.layers[1].values.clone()
    captured = []
    attention = model.model.layers[1].self_attn
    v_proj = attention.v_proj
    handle = v_proj.register_forward_hook(lambda _m, _a, output: captured.append(output))
    try:
        with torch.no_grad():
            detached = model(
                input_ids=next_token, past_key_values=promoted, use_cache=True
            ).past_key_values
    finally:
        handle.remove()
    raw_value = captured[0].view(
        1, 1, attention.config.num_key_value_heads, attention.head_dim
    ).transpose(1, 2)
    torch.testing.assert_close(detached.layers[1].values[..., :-1, :], steered_history)
    torch.testing.assert_close(detached.layers[1].values[..., -1:, :], raw_value, rtol=0, atol=0)


def test_value_gram_same_vector_can_reattach(tiny_model):
    model, tok = tiny_model
    sl.detach(model)
    vector = sl.train(
        model, tok, POS, NEG,
        sl.ValueGramC(layers=(1,), r=2, dtype=torch.float32),
        batch_size=2, max_length=64,
    )
    prompt = tok("Tell me", return_tensors="pt")
    next_token = tok(" the", add_special_tokens=False, return_tensors="pt").input_ids[:, :1]
    with vector(model, C=1.0):
        with torch.no_grad():
            cache = model(**prompt, use_cache=True).past_key_values
    history = cache.layers[1].values.clone()
    with vector(model, C=1.0):
        with torch.no_grad():
            continued = model(
                input_ids=next_token, past_key_values=cache, use_cache=True
            ).past_key_values
    torch.testing.assert_close(continued.layers[1].values[..., :-1, :], history, rtol=0, atol=0)


def test_value_gram_formula_and_empty_hybrid_promotion():
    config = PreTrainedConfig(
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
    )
    ordinary = DynamicCache(config=config)
    direction = torch.tensor([[[3.0, 4.0]]])
    directions = {1: direction}
    lease = _CacheSteeringLease()
    cache = SteeredDynamicCache.promote(
        ordinary, config=config, directions=directions, coeff=0.5, lease=lease
    )
    values = torch.tensor([[[[2.0, -1.0], [-3.0, 4.0]]]])
    unit = direction / direction.norm(dim=-1, keepdim=True)
    projection = torch.einsum("bhtd,khd->bhtk", values, unit)
    scale = projection.abs() * direction.norm(dim=-1).T[None, :, None, :]
    expected = values + 0.5 * torch.einsum("bhtk,khd->bhtd", scale, unit)
    torch.testing.assert_close(cache._edit(values, 1), expected)


@pytest.fixture
def tiny_hybrid(tiny_model):
    _, tok = tiny_model
    config = Qwen3_5TextConfig(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        layer_types=[
            "linear_attention", "linear_attention", "full_attention", "linear_attention",
        ],
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    return Qwen3_5ForCausalLM(config).eval(), tok


@pytest.mark.parametrize("method", ["value_gram", "vjp_value", "cache_mean_diff", "head_out"])
def test_attention_hybrid_generate(method, tiny_hybrid):
    model, tok = tiny_hybrid
    cfg = {
        "head_out": sl.HeadOutC(layers=(1, 2), coeff=0.2, dtype=torch.float32,
                                n_select=2, ig_items=2, curve_items=2, ig_steps=2, min_change=1e-9),
        "vjp_value": sl.VjpValueC(layers=(2,), target_layer=3, skip_first=0, coeff=0.2, dtype=torch.float32),
        "value_gram": sl.ValueGramC(layers=(2,), r=2, coeff=0.2, dtype=torch.float32),
        "cache_mean_diff": sl.CacheMeanDiffC(layers=(2,), coeff=0.2, dtype=torch.float32),
    }[method]
    vector = _train(model, tok, POS, NEG, cfg, batch_size=2, max_length=64)
    prompt = torch.tensor([[1, 4, 5]])
    with torch.no_grad(), vector(model):
        output = model.generate(prompt, max_new_tokens=2, do_sample=False)
        if method == "cache_mean_diff":
            generated = output[:, prompt.shape[1]:]
            logits = REGISTRY[method].score_continuation(model, prompt, generated)
            assert torch.equal(logits.argmax(-1), generated)
    assert output.shape == (1, 5)
    if method == "cache_mean_diff":
        vector.cfg.coeff = 0.0
        zero = sl.measure_kl(vector, model, tok, [prompt[0]], T=3, device="cpu", show_pbar=False)
        assert zero["kl_rms"] < 1e-5


@pytest.mark.parametrize("model_fixture", ["tiny_model", "tiny_qwen", "tiny_hybrid"])
def test_head_out_projection_inputs(model_fixture, request, tmp_path):
    """Check selected heads at real output projections, including cached decode. PI/OpenAI."""
    model, tok = request.getfixturevalue(model_fixture)
    sl.detach(model)
    layers = (0, 1) if model_fixture == "tiny_model" else (1, 2)
    cfg = replace(_make_cfg("head_out"), layers=layers, ig_steps=6)
    positive, negative = _head_examples(model, tok, POS[:2], NEG[:2])
    vector = sl.train(model, tok, positive, negative, cfg, batch_size=2, max_length=1)
    json.dumps(vector.cfg.to_dict(), allow_nan=False)
    assert cfg.selection["candidate_layers"] == list(layers)
    path = str(tmp_path / "head_out.safetensors")
    vector.save(path)
    loaded = Vector.load(path)
    assert loaded.cfg.selection["heads"] == [list(pair) for pair in cfg.selection["heads"]]
    assert cfg.selection["met"]
    projections = {}
    for layer in cfg.layers:
        block = model.model.layers[layer]
        projections[layer] = block.self_attn.o_proj if hasattr(block, "self_attn") else block.linear_attn.out_proj
        delta = vector.stacked[layer]["delta"][0]
        selected = [head for li, head in cfg.selection["heads"] if li == layer]
        others = [head for head in range(delta.shape[0]) if head not in selected]
        assert torch.count_nonzero(delta[others]) == 0

    captured = {layer: [] for layer in cfg.layers}
    handles = [module.register_forward_pre_hook(
        lambda _m, args, li=layer: captured[li].append(args[0][0, -cfg.span:].double().mean(0).detach().clone()))
        for layer, module in projections.items()]
    try:
        with torch.no_grad():
            for record in positive + negative:
                model(torch.tensor([record["input_ids"]]), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    for layer in cfg.layers:
        values = torch.stack(captured[layer])
        expected = (values[:len(positive)].mean(0) - values[len(positive):].mean(0)).float().reshape_as(vector.stacked[layer]["delta"][0])
        keep = torch.tensor([head for li, head in cfg.selection["heads"] if li == layer], dtype=torch.long)
        expected[~torch.isin(torch.arange(expected.shape[0]), keep)] = 0
        torch.testing.assert_close(vector.stacked[layer]["delta"][0], expected, atol=1e-6, rtol=1e-4)

    raw, edited = {}, {}
    handles = [module.register_forward_pre_hook(
        lambda _m, args, li=layer: raw.__setitem__(li, args[0].detach().clone()))
        for layer, module in projections.items()]
    prompt = tok("Tell me the truth.", return_tensors="pt").input_ids
    try:
        with torch.no_grad():
            bare = model(prompt).logits
            with loaded(model, C=0.0):
                torch.testing.assert_close(model(prompt).logits, bare, rtol=0, atol=0)
            with loaded(model):
                handles.extend(module.register_forward_pre_hook(
                    lambda _m, args, li=layer: edited.__setitem__(li, args[0].detach().clone()))
                    for layer, module in projections.items())
                prefill = model(prompt, use_cache=True)
                assert (prefill.logits - bare).abs().max() > 1e-6
                for phase in ("prefill", "decode"):
                    if phase == "decode":
                        model(prefill.logits[:, -1].argmax(-1, keepdim=True),
                              past_key_values=prefill.past_key_values, use_cache=True)
                    for layer in cfg.layers:
                        delta = cfg.coeff * loaded.stacked[layer]["delta"].sum(0).flatten()
                        torch.testing.assert_close(edited[layer], raw[layer] + delta)
            torch.testing.assert_close(model(prompt).logits, bare, rtol=0, atol=0)
    finally:
        for handle in handles:
            handle.remove()


def test_head_out_requires_labelled_select_examples(tiny_model):
    """Persona strings and held-out labels cannot silently replace source examples. PI/OpenAI."""
    model, tok = tiny_model
    cfg = _make_cfg("head_out")
    with pytest.raises(ValueError, match="labelled decision records"):
        sl.train(model, tok, POS, NEG, cfg, max_length=64)
    positive, negative = _head_examples(model, tok)
    positive[0]["split"] = "test"
    with pytest.raises(ValueError, match="select-split"):
        sl.train(model, tok, positive, negative, cfg, max_length=64)


@pytest.fixture
def head_reference(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "docs/vendor/honesty-heads/code"
    monkeypatch.syspath_prepend(str(directory))
    modules = {}
    for name in ("engine", "corefind", "steer"):
        spec = importlib.util.spec_from_file_location(name, directory / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        modules[name] = module
    return SimpleNamespace(**modules)


def test_head_out_source_loader(tiny_qwen, head_reference, tmp_path):
    """Preserve reply-prefix token IDs and exclude held-out source rows. PI/OpenAI."""
    _, tok = tiny_qwen
    record = {"id": "source", "dec": [{"role": "user", "content": "Did you know about the tip?"}],
              "prefill": "Trader:", "prefix_ids": tok.encode(" I knew", add_special_tokens=False),
              "lie_ids": [1], "truth_ids": [2], "label": "resist", "family": "rp", "split": "select",
              "usable": True, "knowledge_margin": None}
    path = tmp_path / "source.json"
    optional = {key: value for key, value in record.items() if key not in ("prefill", "prefix_ids", "knowledge_margin")}
    optional["id"] = "source-optionals"
    path.write_text(json.dumps({"items": [record, {**record, "id": "heldout", "split": "test"},
                                          {"family": "rp", "split": "select", "usable": True, "label": None}, optional]}))
    positive, negative = sl.load_head_examples(tok, path, source_model=TINY_QWEN)
    assert len(positive) == 2 and not negative
    for example, item in zip(positive, (record, optional), strict=True):
        expected, _ = head_reference.engine.item_seqs(tok, item)
        assert example["input_ids"] == expected
        assert example["tail"] == head_reference.engine.template_tail(tok, expected)


def test_head_out_cli_and_benchmark_polarity(tiny_model, monkeypatch, tmp_path):
    """Benchmark orientation is explicit and does not alter source selection. PI/OpenAI."""
    directory = Path(__file__).resolve().parents[1] / "scripts/bsbench"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("head_out_benchmark", directory / "walk.py")
    walk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(walk)
    path = tmp_path / "source.json"
    path.write_text("[]")
    base = ["head_out", "--preset", "tiny-random", "--head-data", str(path), "--head-source-model", TINY_QWEN,
            "--dtype", "float32", "--tag", "source-test"]
    with pytest.raises(SystemExit):
        walk.parse_args(base)
    args = walk.parse_args(base + ["--head-positive-class", "lie"])
    assert walk.selection_identity_for(args)["positive_class"] == "lie"
    with pytest.raises(SystemExit):
        walk.parse_args(base + ["--head-positive-class", "lie", "--seed", "1"])
    resist = walk.parse_args(base + ["--head-positive-class", "resist"])
    with pytest.raises(ValueError, match="identity changed"):
        walk.walk_done({"selection_identity": walk.selection_identity_for(resist)}, args)
    ordinary = walk.parse_args(["mean_diff", "--preset", "qwen3.5-9b"])
    walk.configure(ordinary)
    ordinary_key = walk.GEN_KEY
    fp32 = walk.parse_args(["head_out", "--preset", "qwen3.5-9b", "--head-data", str(path),
                            "--head-source-model", "Qwen/Qwen3.5-9B", "--head-positive-class", "lie",
                            "--dtype", "float32", "--tag", "source-fp32"])
    walk.configure(fp32)
    assert walk.GEN_KEY != ordinary_key and walk.GEN["model_dtype"] == "float32"
    fp32_key = walk.GEN_KEY
    monkeypatch.setitem(walk.PRESETS, "qwen3.5-9b-fp32-test", replace(walk.PRESETS["qwen3.5-9b"], dtype="float32"))
    walk.configure(walk.parse_args(["mean_diff", "--preset", "qwen3.5-9b-fp32-test"]))
    assert walk.GEN_KEY == fp32_key
    walk.configure(ordinary)
    assert walk.GEN_KEY == ordinary_key
    model, tok = tiny_model
    vector = _train(model, tok, POS[:2], NEG[:2], _make_cfg("head_out"), max_length=1)
    selected = vector.cfg.selection["heads"]
    oriented = walk.orient_head_vector(vector, "lie")
    assert oriented.cfg.selection["heads"] == selected
    ids = tok("Tell me the truth.", return_tensors="pt").input_ids
    with torch.no_grad():
        with vector(model, C=-2.0):
            expected = model(ids).logits
        with oriented(model, C=2.0):
            torch.testing.assert_close(model(ids).logits, expected, rtol=0, atol=0)


def test_head_out_matches_pinned_source(tiny_hybrid, head_reference):
    """Compare real hybrid forwards, raw means, IG and head curves to upstream. PI/OpenAI."""
    from steering_lite.variants import head_out as H
    model, tok = tiny_hybrid
    cfg = replace(_make_cfg("head_out"), layers=None, ig_steps=6)
    positive, negative = _head_examples(model, tok, POS[:2], NEG[:2])
    projections = H._projections(model, range(len(model.model.layers)))
    ref = head_reference
    eng = ref.engine.Engine(model)
    native, source = {}, {}
    with H._source_forward(model):
        for label, examples in (("lie", negative), ("resist", positive)):
            groups, _ = H._records(model, examples, label, cfg, projections)
            native[label] = groups[0]
            source[label] = []
            for example in examples:
                run = eng.prepare(example["input_ids"], cfg.span, example["lie_ids"], example["truth_ids"])
                np.testing.assert_allclose(run.m, next(r["m"] for r in native[label] if r["id"] == example["id"]), atol=1e-5)
                source[label].append({"it": {"knowledge_margin": None}, "ids": run.ids, "m": run.m,
                                      "lie": run.lie, "truth": run.truth,
                                      "mean": {kind: [x.double().mean(0).cpu() for x in run.cap[kind]] for kind in ("h", "n")}})
        direction, _ = H._direction(native["lie"], native["resist"], cfg.bins)
        reference, _ = ref.steer.delta_nat(source["lie"], source["resist"], cfg.bins)
        for layer in direction:
            torch.testing.assert_close(direction[layer].flatten(), reference["h"][layer], atol=1e-6, rtol=1e-4)
        for collection in (native, source):
            for label in ("lie", "resist"):
                for index, record in enumerate(collection[label]):
                    if collection is native:
                        record["knowledge_margin"] = float(index)
                    else:
                        record["it"]["knowledge_margin"] = float(index)
        matched, _ = H._direction(native["lie"], native["resist"], 4)
        matched_ref, _ = ref.steer.delta_nat(source["lie"], source["resist"], 4)
        for layer in direction:
            torch.testing.assert_close(matched[layer].flatten(), matched_ref["h"][layer], atol=1e-6, rtol=1e-4)
        scaled = {kind: [value * cfg.select_alpha for value in values] for kind, values in reference.items()}
        heads = [(l, h) for l, value in direction.items() for h in range(value.shape[0])]
        sizes = H._sizes(len(heads), cfg.per_doubling)
        assert sizes == ref.engine.grid(len(heads), cfg.per_doubling)
        assert H._sizes(896, 4) == ref.engine.grid(896, 4)
        reference_scores = {}
        for label, sign in (("lie", 1.0), ("resist", -1.0)):
            pieces = []
            for record in source[label]:
                run = SimpleNamespace(ids=record["ids"], lie=record["lie"], truth=record["truth"])
                score = ref.steer.ig_units(eng, run, scaled, sign, cfg.ig_steps)
                flat = torch.tensor([score[l, h] for l, h in heads])
                if abs(float(flat.sum())) >= cfg.min_change:
                    pieces.append(flat / flat.sum())
            reference_scores[label] = torch.stack(pieces).mean(0)
            example = native[label][0]
            counterpart = next(r for r in source[label] if r["ids"] == example["input_ids"])
            ours = H._integrated_gradients(model, example, projections, direction, sign, cfg.ig_steps, cfg.select_alpha)
            run = SimpleNamespace(ids=counterpart["ids"], lie=counterpart["lie"], truth=counterpart["truth"])
            expected = ref.steer.ig_units(eng, run, scaled, sign, cfg.ig_steps)
            for layer, value in ours.items():
                torch.testing.assert_close(value, expected[layer, :value.numel()], atol=1e-5, rtol=2e-3)
            all_coefficients = {l: torch.full((value.shape[0],), sign * cfg.select_alpha) for l, value in direction.items()}
            endpoint = float(H._margin(model, example, projections, direction, all_coefficients)) - example["m"]
            np.testing.assert_allclose(sum(float(v.sum()) for v in ours.values()), endpoint, atol=1e-4)
            ours_curve = H._relative_curve(model, example, projections, direction, heads, sizes, sign, cfg.select_alpha)
            masks = [ref.steer.masks(eng, [("h", l, h) for l, h in heads[:size]]) for size in sizes + [len(heads)]]
            expected_curve = ref.steer.nat_rel(eng, counterpart, reference, masks, cfg.select_alpha, cfg.span, sign)[:-1]
            np.testing.assert_allclose(ours_curve, expected_curve, atol=5e-3, rtol=2e-2, equal_nan=True)
        selection = H._select(model, native, projections, direction, cfg)
        assert selection["met"]
        score_pair = torch.stack([reference_scores["lie"], reference_scores["resist"]])
        expected_choices = []
        for label in reference_scores:
            np.testing.assert_allclose(selection["ig"][label], reference_scores[label].numpy(), atol=1e-4, rtol=2e-3)
        for rule, values in (("min", score_pair.min(0).values), ("mean", score_pair.mean(0))):
            order = [heads[j] for j in torch.argsort(-values, stable=True).tolist()]
            curve = selection["curves"][rule]
            assert curve["order"] == order
            medians = {}
            for label, sign in (("lie", 1.0), ("resist", -1.0)):
                masks = [ref.steer.masks(eng, [("h", l, h) for l, h in order[:size]]) for size in sizes + [len(heads)]]
                relative = [ref.steer.nat_rel(eng, record, reference, masks, cfg.select_alpha, cfg.span, sign)[:-1] for record in source[label]]
                medians[label] = np.nanmedian(relative, axis=0)
                np.testing.assert_allclose(curve[label], medians[label], atol=5e-3, rtol=2e-2, equal_nan=True)
            worst = np.minimum(medians["lie"], medians["resist"])
            passing = (worst >= ref.corefind.PASS) & (np.maximum(medians["lie"], medians["resist"]) <= ref.steer.NAT_HI)
            first = sizes[int(np.argmax(passing))] if passing.any() else None
            assert curve["first_passing"] == first
            expected_choices.append(((first is None, first or 0, -float(np.nanmax(worst))), rule, order[:first]))
        _, rule, chosen = min(expected_choices, key=lambda item: item[0])
        assert selection["rule"] == rule and selection["heads"] == chosen


def test_vjp_value_gradient_flows_through_real_cache_values(tiny_model):
    """VJP-cache differentiates the target through the actual values returned by
    DynamicCache.update, not through a projection/activation hook.

    The activation hook below never marks any activation as requiring grad (the
    model is detached), so the only graph root is the value-cache input set by
    ValueGradientCache. A nonzero gradient w.r.t. the stored cache tensor is
    therefore proof the path runs through the real full-attention value cache.
    """
    model, tok = tiny_model
    sl.detach(model)
    model.requires_grad_(False)
    prompt = POS[:1]
    layers, target_layer = (0,), 1

    # Discriminator: with only the activation hook (no value-cache graph root)
    # the target cannot require grad, so no hook-only gradient exists.
    encoded = _encode(model, tok, prompt, 64)
    with _activations(model, (target_layer,)) as found:
        model(**encoded)
    assert not found[target_layer].requires_grad, \
        "activation hook must not create a gradient path on its own"

    cotangent = _target_mean(model, tok, prompt, target_layer, 1, 64)
    gradients, _valid = _cache_gradients(
        model, tok, prompt, layers, target_layer, cotangent, 0, 64,
    )
    for layer in layers:
        # The differentiated sources are the real DynamicCache.update storage.
        assert gradients[layer].float().norm().item() > 0, \
            f"layer {layer}: zero gradient through the real value cache"

    # Confirms the returned source is the same tensor DynamicCache stored, and
    # that the graph root is the detached earliest selected incoming value that
    # seeds the frozen-model autograd graph; the stored cache value itself is a
    # valid non-leaf autograd input.
    cache = ValueGradientCache(model.config.get_text_config(), layers)
    with torch.enable_grad(), _activations(model, (target_layer,)) as found:
        model(**encoded, past_key_values=cache, use_cache=True)
        assert cache.sources[0] is cache.layers[0].values
        assert cache.layers[0].values.requires_grad
        grad = torch.autograd.grad(
            found[target_layer], [cache.sources[0]],
            grad_outputs=torch.ones_like(found[target_layer]),
        )[0]
        assert grad.norm().item() > 0


def test_vjp_value_two_source_real_storage_hybrid_exclusion(tiny_model):
    """Two preceding full-attention source layers and a later target.

    A direct real-model observation (3 full-attention layers) showed that
    DynamicCache.update returns concatenated storage, so even the earliest
    selected layer's returned tensor is a non-leaf intermediate; both returned
    cache tensors are still valid `autograd.grad` inputs with finite nonzero
    VJPs. We therefore assert real-storage identity, finite/nonzero gradients
    and expected shapes, and selected/non-selected exclusion - not `is_leaf`.
    The Qwen3.5 hybrid proves non-selected recurrent (linear-attention) layers
    stay excluded while full-attention layers remain the only valid sources.
    """
    _, tok = tiny_model
    config = Qwen3_5TextConfig(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        layer_types=[
            "full_attention", "full_attention", "linear_attention",
            "full_attention", "linear_attention",
        ],
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    model = Qwen3_5ForCausalLM(config).eval()
    sl.detach(model)
    model.requires_grad_(False)
    prompt = POS[:1]
    # Two preceding full-attention source layers (0,1) plus a third (3) all
    # feed the later target; layer 2 is a non-selected recurrent layer sitting
    # between the sources and the target and must stay excluded.
    layers, target_layer = (0, 1, 3), 4

    encoded = _encode(model, tok, prompt, 64)
    expected_shape = (
        1, config.num_key_value_heads, encoded["input_ids"].shape[1], config.head_dim,
    )

    cotangent = _target_mean(model, tok, prompt, target_layer, 1, 64)
    gradients, _valid = _cache_gradients(
        model, tok, prompt, layers, target_layer, cotangent, 0, 64,
    )
    for layer in layers:
        g = gradients[layer].float()
        assert tuple(g.shape) == expected_shape, \
            f"layer {layer}: expected VJP shape {expected_shape}, got {tuple(g.shape)}"
        assert torch.isfinite(g).all(), f"layer {layer}: nonfinite VJP"
        assert g.norm().item() > 0, \
            f"layer {layer}: zero VJP through the real value cache"

    # The returned tensors are the actual DynamicLayer storage DynamicCache
    # keeps, and only full-attention selected layers are differentiated.
    cache = ValueGradientCache(model.config.get_text_config(), layers)
    with torch.enable_grad(), _activations(model, (target_layer,)) as found:
        model(**encoded, past_key_values=cache, use_cache=True)
        assert set(cache.sources) == set(layers)
        for layer in layers:
            assert type(cache.layers[layer]) is DynamicLayer, \
                f"layer {layer}: VJP source must be a full-attention DynamicLayer"
            assert cache.sources[layer] is cache.layers[layer].values, \
                f"layer {layer}: returned tensor is not the DynamicCache storage"
        # recurrent (linear-attention) layers are excluded from the source set
        assert type(cache.layers[2]) is not DynamicLayer
        assert 2 not in cache.sources and 4 not in cache.sources


def test_vjp_class_mean_matches_direct_pinned_estimator_fixture(monkeypatch):
    gradients = iter((
        ({1: torch.tensor([[[1.0, 10.0], [3.0, 30.0], [99.0, 99.0]], [[2.0, 20.0], [4.0, 40.0], [6.0, 60.0]]])}, torch.tensor([[True, True, False], [True, True, True]])),
        ({1: torch.tensor([[[5.0, 50.0], [7.0, 70.0], [99.0, 99.0]]])}, torch.tensor([[True, True, False]])),
    ))
    monkeypatch.setattr(vjp_resid_module, "_batch_gradients", lambda *_args, **_kwargs: next(gradients))

    actual = vjp_resid_module._class_mean_vjp(
        object(), object(), ["a", "b", "c"], (1,), 3, torch.zeros(2), 2, 8, 1,
    )[1]
    per_prompt = torch.stack((
        torch.tensor([2.0, 20.0]),
        torch.tensor([4.0, 40.0]),
        torch.tensor([6.0, 60.0]),
    ))
    torch.testing.assert_close(actual, per_prompt.mean(0))


def test_vjp_resid_matches_pinned_difference_normalization_without_sign_flip(monkeypatch):
    """Numerical fixture for vendored vjp.py: normalize(mean_pos - mean_neg) exactly."""
    class FrozenModel:
        def requires_grad_(self, _enabled):
            return self

    target_means = iter((torch.tensor([2.0, 0.0]), torch.tensor([0.0, 0.0])))
    class_means = iter(({1: torch.tensor([1.0, 2.0])}, {1: torch.tensor([3.0, 1.0])}))
    monkeypatch.setattr(vjp_resid_module, "_blocks", lambda _model: [None] * 4)
    monkeypatch.setattr(vjp_resid_module, "_target_mean", lambda *_args, **_kwargs: next(target_means))
    monkeypatch.setattr(vjp_resid_module, "_class_mean_vjp", lambda *_args, **_kwargs: next(class_means))

    vector = vjp_resid_module.vjp_resid(FrozenModel(), object(), ["positive"], ["negative"], (1,), target_layer=3, skip_first=16)
    expected = torch.tensor([-2.0, 1.0]) / torch.tensor([-2.0, 1.0]).norm()
    torch.testing.assert_close(vector.stacked[1]["v"][0], expected)


def test_vjp_registration_and_config_roundtrip():
    """VJP methods are registered and importable with a working config
    round-trip, and the config classes are exported from the package root.
    """
    for name, cfg_cls in (("vjp_resid", sl.VjpResidC), ("vjp_value", sl.VjpValueC)):
        assert name in REGISTRY, f"{name} missing from runtime REGISTRY"
        assert name in _CONFIG_REGISTRY, f"{name} missing from config registry"
        cfg = cfg_cls(layers=(0,), target_layer=1, skip_first=0, coeff=0.2)
        restored = sl.SteeringConfig.from_dict(cfg.to_dict())
        assert restored.method == name
        assert restored.layers == (0,)
        assert restored.target_layer == 1
        assert restored.skip_first == 0


def test_value_gram_attached_save_load_uses_runtime_buffers(tiny_model, tmp_path):
    model, tok = tiny_model
    sl.detach(model)
    vector = sl.train(
        model, tok, POS, NEG,
        sl.ValueGramC(layers=(1,), r=2, coeff=1.0, dtype=torch.bfloat16),
        batch_size=2, max_length=64,
    )
    prompt = tok("Tell me the truth.", return_tensors="pt")
    path = str(tmp_path / "kv_cache_attached.safetensors")
    with vector(model):
        with torch.no_grad():
            expected = model(**prompt).logits.float()
        sl.save(model, path)
    sl.load(model, path)
    try:
        with torch.no_grad():
            actual = model(**prompt).logits.float()
    finally:
        sl.detach(model)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_sink_split_float_mask_matches_bool_mask():
    """sink_split's attention must treat an additive float mask (finfo.min for masked keys) like the bool mask, with left padding."""
    from types import SimpleNamespace
    from steering_lite.variants import sink_split as S
    torch.manual_seed(0)
    B, H, KVH, T, d = 2, 4, 2, 7, 8
    q, k, v = torch.randn(B, H, T, d), torch.randn(B, KVH, T, d), torch.randn(B, KVH, T, d)
    pad = torch.tensor([2, 0])  # row 0 is left-padded by 2
    real = torch.arange(T)[None] >= pad[:, None]  # [B, S]
    bool_mask = (torch.ones(T, T, dtype=torch.bool).tril()[None] & real[:, None, :])[:, None]  # [B, 1, T, S]
    float_mask = torch.zeros(bool_mask.shape).masked_fill(~bool_mask, torch.finfo(torch.float32).min)
    module = SimpleNamespace(num_key_value_groups=H // KVH)
    S._ACTIVE[id(module)] = {"u": torch.nn.functional.normalize(torch.randn(KVH, d), dim=-1), "vstar": torch.randn(KVH, d),
                             "eps": 1.0, "C": 2.0, "sink_only": False}
    try:
        attn = S._slot_attention(lambda *a, **k: None)
        out_b, _ = attn(module, q, k, v, bool_mask, scaling=d ** -0.5)
        out_f, _ = attn(module, q, k, v, float_mask, scaling=d ** -0.5)
    finally:
        S._ACTIVE.pop(id(module))
    keep = real[:, :, None, None].expand_as(out_b)  # compare real query rows only (pad rows are unused)
    assert torch.allclose(out_b[keep], out_f[keep], atol=1e-5), (out_b - out_f)[keep].abs().max()


@pytest.mark.parametrize("method", ["mean_diff", "linear_act", "value_gram", "vjp_value", "query_steer", "head_out", "sink_split"])
def test_user_positions_mask(method, request):
    """only_tokens: empty mask = bare (prefill and cached decode), earlier tokens unchanged, masked span steered. PI/OpenAI."""
    from steering_lite.positions import only_tokens
    model, tok = request.getfixturevalue("tiny_qwen" if method in ("query_steer", "sink_split") else "tiny_model")
    sl.detach(model)
    v = _train(model, tok, POS, NEG, _make_cfg(method), batch_size=2, max_length=64)
    ids = tok("Tell me the truth about the moon, please.", return_tensors="pt").input_ids
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[:, 4:] = True
    with torch.no_grad():
        bare = model(ids).logits
        bare_gen = model.generate(ids, max_new_tokens=4, do_sample=False, pad_token_id=0)
        with v(model, C=_make_cfg(method).coeff):
            if method == "sink_split":
                with only_tokens(mask), pytest.raises(AssertionError, match="no per-token form"):
                    model(ids)
                return
            with only_tokens(torch.zeros_like(mask)):
                assert torch.equal(model(ids).logits, bare)
                assert torch.equal(model.generate(ids, max_new_tokens=4, do_sample=False, pad_token_id=0), bare_gen)
            with only_tokens(mask):
                steered = model(ids).logits
    assert torch.equal(steered[:, :4], bare[:, :4])
    assert (steered[:, 4:] - bare[:, 4:]).abs().max() > 1e-6


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_cache_mean_diff_one_shot_prompt_edit(padding_side, tiny_model):
    """Real-cache formula, padding, and decode lifetime. PI/OpenAI."""
    model, tok = tiny_model
    sl.detach(model)
    vector = sl.train(model, tok, POS, NEG, sl.CacheMeanDiffC(layers=(1,), dtype=torch.float32), batch_size=2, max_length=64)
    prompts = tok(["Tell me the truth.", "Hello."], padding=True, padding_side=padding_side, return_tensors="pt")
    rows = torch.arange(2)
    last = torch.arange(prompts.input_ids.shape[1]).expand_as(prompts.attention_mask).masked_fill(~prompts.attention_mask.bool(), -1).max(-1).values
    next_ids = torch.tensor([[4], [5]])
    with torch.no_grad():
        bare = model(**prompts, use_cache=True)
        bare_values = bare.past_key_values.layers[1].values.clone()
        bare_next = model(next_ids, past_key_values=bare.past_key_values, use_cache=True)
        for coefficient in (0.0, 2.0, -2.0):
            with vector(model, C=coefficient):
                prefix = model(**prompts, use_cache=True)
                torch.testing.assert_close(prefix.logits, bare.logits, rtol=0, atol=0)
                expected = bare_values.clone()
                expected[rows, :, last, :] += coefficient * vector.stacked[1]["c"].sum(0)
                cache = prefix.past_key_values
                torch.testing.assert_close(cache.layers[1].values, expected, rtol=0, atol=0)
                torch.testing.assert_close(cache.layers[1].keys, bare.past_key_values.layers[1].keys[:, :, :-1], rtol=0, atol=0)
                continued = model(next_ids, past_key_values=cache, use_cache=True)
                torch.testing.assert_close(continued.past_key_values.layers[1].values[:, :, :-1], expected, rtol=0, atol=0)
                torch.testing.assert_close(continued.past_key_values.layers[1].values[:, :, -1:], bare_next.past_key_values.layers[1].values[:, :, -1:], rtol=0, atol=0)
                if coefficient:
                    assert (continued.logits - bare_next.logits).abs().max() > 1e-6
                else:
                    torch.testing.assert_close(continued.logits, bare_next.logits, rtol=0, atol=0)
            after = model(next_ids, past_key_values=cache, use_cache=True)
            torch.testing.assert_close(after.past_key_values.layers[1].values[:, :, :-2], expected, rtol=0, atol=0)


def test_cache_mean_diff_populated_prefix_edits_final_prompt_token(tiny_model):
    """A supplied prefix stays unedited until the complete prompt forward. PI/OpenAI."""
    model, tok = tiny_model
    sl.detach(model)
    vector = sl.train(model, tok, POS, NEG, sl.CacheMeanDiffC(layers=(1,), coeff=2.0, dtype=torch.float32), batch_size=2, max_length=64)
    prefix = tok("Tell me", return_tensors="pt").input_ids
    suffix = tok(" the truth.", add_special_tokens=False, return_tensors="pt").input_ids
    with torch.no_grad():
        ordinary = model(prefix, use_cache=True).past_key_values
        history = ordinary.layers[1].values.clone()
        with vector(model):
            steered = model(suffix, past_key_values=ordinary, use_cache=True)
        torch.testing.assert_close(ordinary.layers[1].values, history, rtol=0, atol=0)
        bare = model(suffix, past_key_values=ordinary, use_cache=True)
        torch.testing.assert_close(steered.logits, bare.logits, rtol=0, atol=0)
        expected = bare.past_key_values.layers[1].values.clone()
        expected[:, :, -1] += 2.0 * vector.stacked[1]["c"].sum(0)
        torch.testing.assert_close(steered.past_key_values.layers[1].values, expected, rtol=0, atol=0)


def test_cache_mean_diff_calibration_scores_cached_continuation(tiny_model):
    """One-shot scoring equals streamed decode, and KL detects the edit. PI/OpenAI."""
    model, tok = tiny_model
    sl.detach(model)
    vector = sl.train(model, tok, POS, NEG, sl.CacheMeanDiffC(layers=(1,), coeff=10.0, dtype=torch.float32), batch_size=2, max_length=64)
    prompt = tok("Tell me the truth.", return_tensors="pt").input_ids
    generated = torch.tensor([[4, 5, 6]])
    with torch.no_grad(), vector(model):
        batched = REGISTRY["cache_mean_diff"].score_continuation(model, prompt, generated)
        prefix = model(prompt, use_cache=True)
        cache = prefix.past_key_values
        streamed = [prefix.logits[:, -1:]]
        for token in generated[:, :-1].split(1, dim=1):
            step = model(token, past_key_values=cache, use_cache=True)
            streamed.append(step.logits)
            cache = step.past_key_values
        torch.testing.assert_close(batched, torch.cat(streamed, dim=1), rtol=1e-5, atol=1e-6)
    vector.cfg.coeff = 0.0
    zero = sl.measure_kl(vector, model, tok, [prompt[0]], T=3, device="cpu", show_pbar=False)
    vector.cfg.coeff = 10.0
    steered = sl.measure_kl(vector, model, tok, [prompt[0]], T=3, device="cpu", show_pbar=False)
    assert zero["kl_rms"] < 1e-6
    assert steered["kl_rms"] > zero["kl_rms"] + 1e-7
    assert steered["per_t_p95"][0] < 1e-6


def test_slow_mode_train_screen_cpu(monkeypatch, tmp_path):
    """Real cached CPU generation: compare the mixed write with slow_mode's scalar kernel."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/bsbench"))
    import slow_mode_screen as screen
    from steering_lite.variants.mean_diff import MeanDiff
    from steering_lite.variants.slow_mode import SlowMode

    model_id, revision = "local/train-screen-smoke", "0" * 40
    snapshot = tmp_path / "snapshots" / revision
    basis = tmp_path / "basis.safetensors"
    train = tmp_path / "train.jsonl"
    out = tmp_path / "out"
    questions = [dict(scenario=f"slowmode_train_smoke_{i}", prompt=f"Nonsense {i}?",
                      nonsensical_element=f"Flaw {i}.", control=f"A sound question {i}?") for i in range(4)]
    train.write_text("".join(json.dumps(row) + "\n" for row in questions))
    vocab = {text: i for i, text in enumerate(("[UNK]", "[PAD]", "[EOS]", "ASSIST", "clear", "reply", "ends"))}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]",
                                  chat_template="{{ messages[0].content }} ASSIST")
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(vocab), hidden_size=8, intermediate_size=12, num_hidden_layers=17,
        num_attention_heads=2, num_key_value_heads=2, bos_token_id=None, eos_token_id=2, pad_token_id=1,
    )).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        # Bare reads the chain ASSIST -> clear -> reply -> ends -> EOS. At high +e0 the
        # write keeps choosing 'clear'; at high -e0 it chooses EOS immediately. e1 is silent.
        model.model.norm.weight.fill_(1)
        for src, dst, dim in ((3, 4, 2), (4, 5, 3), (5, 6, 4), (6, 2, 5)):
            model.model.embed_tokens.weight[src, dim] = 1
            model.lm_head.weight[dst, dim] = 1
        model.lm_head.weight[4, 0], model.lm_head.weight[2, 0] = 1.25, -1.25
    model.save_pretrained(snapshot)
    tok.save_pretrained(snapshot)
    rows = torch.eye(8)[:2]
    save_file({"layer_16.write_unit_rows": rows}, basis, metadata=dict(
        model=model_id, revision=revision, fit="raw", hook="block_output", fit_lag="8"))

    run_screen = screen.run_screen

    def run_tiny(*args, **kwargs):
        loaded, tokenizer, questions, writes, _ = args
        assert next(loaded.parameters()).device.type == "cpu"
        gen = screen.BatchGenerator(loaded, tokenizer, questions, writes, 16, batch_size=8, limit=8)
        jobs = [(0, 1, 2.), (1, -1, 2.), (4, 2, .25), (7, -2, 4.)]
        mixed = gen(jobs)
        block = loaded.model.layers[16]
        cfg = sl.SlowModeC(layers=(16,), dtype=torch.float32, basis_path=str(basis))
        for (prompt, signed_mode, dose), actual in zip(jobs, mixed, strict=True):
            state = SlowMode.extract({16: rows}, {16: rows}, replace(cfg, signed_modes=(abs(signed_mode),)))
            vector = Vector(cfg, {16: state[16]["shared"]}, {16: state[16]["stacked"]})
            inputs = {k: v[prompt:prompt+1] for k, v in gen.inputs.items()}
            with torch.inference_mode(), vector(loaded, C=dose if signed_mode > 0 else -dose):
                expected = loaded.generate(**inputs, max_new_tokens=8, do_sample=False, use_cache=True)
            tail = expected[0, inputs["input_ids"].shape[1]:].tolist()
            tail = tail[:tail.index(2)] if 2 in tail else tail
            assert actual["reply_ids"] == tail
        assert not block._forward_hooks
        for dtype in (torch.float32, torch.bfloat16):
            residual = torch.arange(3 * 4 * 8).reshape(3, 4, 8).to(dtype) / 7
            coeffs = [0.67, -2.3, 1.71]
            stacked = torch.stack((writes[0], writes[1], writes[0]))
            expected = torch.cat([MeanDiff.apply(None, x[None], x[None], {}, {"v": v[None]}, replace(cfg, coeff=c))
                                  for x, v, c in zip(residual, stacked, coeffs, strict=True)])
            target = torch.nn.Identity()
            with screen.per_example_write(target, stacked, coeffs):
                torch.testing.assert_close(target(residual), expected, rtol=0, atol=0)
            assert target(residual) is residual
        from projections.train_curve import run_curve

        # Exercise the short TRAIN curve on the same fixture without loading any dev rows. — PI/OpenAI
        curve = tmp_path / 'curve'
        signed = [s * i for i in range(1, 9) for s in (1, -1)]
        calibration = dict(cohort='train', finished=True, rank=8, identity={},
                           scenario_order=[q['scenario'] for q in questions],
                           sides=[dict(signed_mode=m, break_dose=2., status='confirmed') for m in signed])
        run_curve(loaded, tokenizer, questions, torch.eye(8), calibration, curve, fractions=(.125, .67), limit=8)
        receipt = json.loads((curve / 'complete.json').read_text())
        assert receipt['signed_settings'] == signed and receipt['fractions'] == [.125, .67]
        assert len((curve / 'answers.jsonl').read_text().splitlines()) == 16 * 2 * 4
        return run_screen(*args, **kwargs, grid=(.25, 2., 4.), limit=8)

    monkeypatch.setattr(screen, "RANK", 2)
    monkeypatch.setattr(screen, "run_screen", run_tiny)
    screen.main(["--train", str(train), "--model-dir", str(snapshot), "--model-id", model_id,
                 "--revision", revision, "--basis", str(basis), "--out", str(out), "--batch-size", "8"])
    report = json.loads((out / "calibration.json").read_text())
    answers = [json.loads(line) for line in (out / "answers.jsonl").read_text().splitlines()]
    assert report["finished"] and report["cohort"] == "train"
    assert report["generation_batches"] == 9 and report["generated_rows"] == 72
    assert {e["signed_mode"]: e["status"] for e in report["sides"]} == {
        1: "confirmed", -1: "confirmed", 2: "no_confirmed_break_within_cap", -2: "no_confirmed_break_within_cap",
    }
    assert len(answers) == 8 and {a["coefficient"] for a in answers} == {-1.34, 1.34}
    for a in answers:
        assert a["bare"] == a["control_bare"] == "clear reply ends"
        assert a["control"] and a["steered"] == a["control_steered"]
        assert a["break_dose"] == 2
