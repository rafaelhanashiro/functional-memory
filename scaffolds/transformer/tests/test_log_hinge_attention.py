"""CPU and GPU correctness tests for the three-parameter monotone log-hinge attention kernel."""

from __future__ import annotations

from dataclasses import replace
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from scaffolds.transformer.attention.backends.fused_log_hinge import fused_log_hinge
from scaffolds.transformer.attention.log_hinge import (
    ALPHA_NEG,
    ALPHA_POS,
    QUERY_KERNEL,
    TAU,
    inverse_softplus,
    log_hinge_attention,
)
from scaffolds.transformer.attention.output_scaling import scale_attention_output
from scaffolds.transformer.attention.parameters import attention_parameter_specs
from scaffolds.transformer.configs import Config, validate_config
from scaffolds.transformer.models import build_model
from scaffolds.transformer.training.diagnostics import attention_diagnostics
from scaffolds.transformer.training.optim import attention_weight_decay_mask


def _numpy_fp64_reference(q, k, v, beta_neg, beta_pos, tau, do):
    """Independent host FP64 oracle for forward and all six gradients (holding row max constant)."""
    q64, k64, v64, do64 = (np.asarray(x, dtype=np.float64) for x in (q, k, v, do))
    bn64, bp64, tau64 = (np.asarray(x, dtype=np.float64) for x in (beta_neg, beta_pos, tau))
    batch, time, heads, dq = q64.shape
    inv_sqrt_d = 1.0 / math.sqrt(dq)

    scores = np.einsum("bthd,bkhd->bhtk", q64, k64) * inv_sqrt_d
    causal = np.tril(np.ones((time, time), dtype=bool))[None, None, :, :]
    bn = bn64.swapaxes(1, 2)[..., None]
    bp = bp64.swapaxes(1, 2)[..., None]
    tv = tau64.swapaxes(1, 2)[..., None]

    u = np.where(causal, scores - tv, 0.0)
    sp_pos = np.maximum(u, 0.0) + np.log1p(np.exp(-np.abs(u)))
    sp_neg = np.maximum(-u, 0.0) + np.log1p(np.exp(-np.abs(u)))
    sig = np.where(u >= 0.0, 1.0, np.exp(-np.abs(u))) / (1.0 + np.exp(-np.abs(u)))
    logits = bp * sp_pos + bn * (tv - sp_neg)

    shift = np.max(np.where(causal, logits, -np.inf), axis=-1)
    weights = np.exp(np.where(causal, logits - shift[..., None], -np.inf))
    out = np.einsum("bhtk,bkhd->bthd", weights, v64)

    dp = np.einsum("bthd,bkhd->bhtk", do64, v64)
    dlog = np.where(causal, dp * weights, 0.0)
    diff = bp - bn
    ds = dlog * (bn + diff * sig)

    grad_q = np.einsum("bhtk,bkhd->bthd", ds, k64) * inv_sqrt_d
    grad_k = np.einsum("bhtk,bthd->bkhd", ds, q64) * inv_sqrt_d
    grad_v = np.einsum("bhtk,bthd->bkhd", weights, do64)
    grad_bn = np.sum(dlog * (tv - sp_neg), axis=-1).swapaxes(1, 2)
    grad_bp = np.sum(dlog * sp_pos, axis=-1).swapaxes(1, 2)
    grad_tau = (-diff[..., 0] * np.sum(dlog * sig, axis=-1)).swapaxes(1, 2)
    return out, shift.swapaxes(1, 2), (grad_q, grad_k, grad_v, grad_bn, grad_bp, grad_tau)


def _sample_inputs(batch, time, heads, dq, dv, *, seed=0, dtype=jnp.float32, score_scale=1.0):
    rng = np.random.default_rng(seed)
    q = jnp.asarray(rng.standard_normal((batch, time, heads, dq)) * score_scale, dtype=dtype)
    k = jnp.asarray(rng.standard_normal((batch, time, heads, dq)) * score_scale, dtype=dtype)
    v = jnp.asarray(rng.standard_normal((batch, time, heads, dv)), dtype=dtype)
    bn = jnp.asarray(rng.uniform(0.3, 2.2, size=(batch, time, heads)), dtype=jnp.float32)
    bp = jnp.asarray(rng.uniform(0.3, 3.0, size=(batch, time, heads)), dtype=jnp.float32)
    tau = jnp.asarray(rng.uniform(-2.0, 2.0, size=(batch, time, heads)), dtype=jnp.float32)
    do = jnp.asarray(rng.standard_normal((batch, time, heads, dv)), dtype=dtype)
    return q, k, v, bn, bp, tau, do


def _vjp_fn(fn, q, k, v, bn, bp, tau, do):
    (out, shift), vjp = jax.vjp(fn, q, k, v, bn, bp, tau)
    grads = vjp((do, jnp.zeros_like(shift)))
    return out, shift, grads


def test_blocked_matches_fp64_oracle_forward_and_all_gradients():
    q, k, v, bn, bp, tau, do = _sample_inputs(2, 41, 3, 16, 16, seed=7)
    out, shift, grads = _vjp_fn(
        lambda *a: log_hinge_attention(*a, backend="blocked"),
        q, k, v, bn, bp, tau, do,
    )
    ref_out, ref_shift, ref_grads = _numpy_fp64_reference(q, k, v, bn, bp, tau, do)
    np.testing.assert_allclose(np.asarray(out), ref_out, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(shift), ref_shift, rtol=1e-5, atol=1e-5)
    for got, expected in zip(grads, ref_grads, strict=True):
        np.testing.assert_allclose(np.asarray(got), expected, rtol=2e-5, atol=2e-5)


def test_special_cases_exp_and_exp_plus_exp2s_and_extreme_score_stability():
    q, k, v, _, _, _, do = _sample_inputs(1, 24, 2, 16, 16, seed=11)
    ones = jnp.ones(q.shape[:3], jnp.float32)
    twos = jnp.full(q.shape[:3], 2.0, jnp.float32)
    zeros = jnp.zeros(q.shape[:3], jnp.float32)

    # (1, 1, 0) equals exact exp(s) after head RMSNorm.
    y_hinge, m_hinge = log_hinge_attention(q, k, v, ones, ones, zeros, backend="blocked")
    norm_scale = jnp.ones((q.shape[2], v.shape[-1]), jnp.float32)
    o_hinge = scale_attention_output(
        y_hinge, "head_rms_norm", output_norm_scale=norm_scale, output_shift=m_hinge, head_rms_prescale="max_abs"
    )
    from scaffolds.transformer.attention.unnormalized import unnormalized_attention

    y_exp, m_exp = unnormalized_attention(q, k, v, backend="blocked", exp_shift="row_max")
    o_exp = scale_attention_output(
        y_exp, "head_rms_norm", output_norm_scale=norm_scale, output_shift=m_exp, head_rms_prescale="max_abs"
    )
    np.testing.assert_allclose(np.asarray(o_hinge), np.asarray(o_exp), rtol=1e-5, atol=1e-5)

    # (1, 2, 0) equals exact e^s + e^(2s).
    y_e2, m_e2 = log_hinge_attention(q, k, v, ones, twos, zeros, backend="blocked")
    s64 = np.einsum("bthd,bkhd->bhtk", np.asarray(q, np.float64), np.asarray(k, np.float64)) / math.sqrt(q.shape[-1])
    causal = np.tril(np.ones((q.shape[1], q.shape[1]), dtype=bool))[None, None, :, :]
    w64 = np.where(causal, np.exp(s64) + np.exp(2.0 * s64), 0.0)
    raw_out = np.einsum("bhtk,bkhd->bthd", w64, np.asarray(v, np.float64))
    ref_out = raw_out / np.sqrt(np.mean(raw_out ** 2, axis=-1, keepdims=True) + 1e-6)
    got_out = scale_attention_output(
        y_e2, "head_rms_norm", output_norm_scale=norm_scale, output_shift=m_e2, head_rms_prescale="max_abs"
    )
    np.testing.assert_allclose(np.asarray(got_out), ref_out, rtol=1e-5, atol=1e-5)

    # Extreme score magnitudes (s ~ +-200) must stay completely finite in forward and backward.
    q_big, k_big, v_big, bn, bp, tau, do_big = _sample_inputs(1, 16, 2, 16, 16, seed=19, score_scale=15.0)
    out_big, shift_big, grads_big = _vjp_fn(
        lambda *a: log_hinge_attention(*a, backend="blocked"),
        q_big, k_big, v_big, bn, bp, tau, do_big,
    )
    assert np.isfinite(np.asarray(out_big)).all()
    assert np.isfinite(np.asarray(shift_big)).all()
    assert all(np.isfinite(np.asarray(g)).all() for g in grads_big)


@pytest.mark.parametrize("scale", [0.5, 4.0, 40.0, 150.0])
def test_fused_tile_arithmetic_matches_fp64_on_cpu(scale):
    """Check the fused kernel's tile logits, shifted weights, and partial derivatives on CPU against FP64."""
    from scaffolds.transformer.attention.backends import fused_log_hinge as fused

    rng = np.random.default_rng(int(scale * 10) + 3)
    rows, keys = 16, 64
    s = jnp.asarray(rng.standard_normal((rows, keys)) * scale, jnp.float32)
    causal = jnp.asarray(np.tril(np.ones((rows, keys), dtype=bool), k=keys - rows))
    bn = jnp.asarray(rng.uniform(0.2, 2.5, size=(rows,)), jnp.float32)
    bp = jnp.asarray(rng.uniform(0.2, 3.0, size=(rows,)), jnp.float32)
    tau = jnp.asarray(rng.uniform(-3.0, 3.0, size=(rows,)), jnp.float32)
    dp = jnp.asarray(rng.standard_normal((rows, keys)), jnp.float32)

    logits, _, _, _ = fused._tile_logits(s, causal, bn, bp, tau)
    shift = jnp.max(jnp.where(causal, logits, -jnp.inf), axis=1)
    values, slope, d_bp_term, d_bn_term, sig, diff = fused._tile_weights_and_derivatives(
        s, causal, shift, bn, bp, tau
    )
    dlog = jnp.where(causal, dp * values, 0.0)
    got = (
        np.asarray(values, np.float64),
        np.asarray(dlog * slope, np.float64),
        np.asarray(jnp.sum(dlog * d_bn_term, axis=1), np.float64),
        np.asarray(jnp.sum(dlog * d_bp_term, axis=1), np.float64),
        np.asarray(-diff * jnp.sum(dlog * sig, axis=1), np.float64),
    )

    s64 = np.asarray(s, np.float64)
    c64 = np.asarray(causal)
    bn64, bp64, tau64 = np.asarray(bn, np.float64)[:, None], np.asarray(bp, np.float64)[:, None], np.asarray(tau, np.float64)[:, None]
    u64 = np.where(c64, s64 - tau64, 0.0)
    sp_pos64 = np.maximum(u64, 0.0) + np.log1p(np.exp(-np.abs(u64)))
    sp_neg64 = np.maximum(-u64, 0.0) + np.log1p(np.exp(-np.abs(u64)))
    sig64 = np.where(u64 >= 0.0, 1.0, np.exp(-np.abs(u64))) / (1.0 + np.exp(-np.abs(u64)))
    logits64 = bp64 * sp_pos64 + bn64 * (tau64 - sp_neg64)
    shift64 = np.max(np.where(c64, logits64, -np.inf), axis=1, keepdims=True)
    w64 = np.exp(np.where(c64, logits64 - shift64, -np.inf))
    dlog64 = np.where(c64, np.asarray(dp, np.float64) * w64, 0.0)
    want = (
        w64,
        dlog64 * (bn64 + (bp64 - bn64) * sig64),
        np.sum(dlog64 * (tau64 - sp_neg64), axis=1),
        np.sum(dlog64 * sp_pos64, axis=1),
        -(bp64[:, 0] - bn64[:, 0]) * np.sum(dlog64 * sig64, axis=1),
    )
    for g, w in zip(got, want, strict=True):
        assert np.isfinite(g).all()
        np.testing.assert_allclose(g, w, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("mode,beta_pos", [("static", 1.0), ("static", 2.0), ("query", 2.0)])
def test_model_parameters_decay_mask_and_diagnostics(mode, beta_pos):
    config = Config()
    config = replace(
        config,
        data=replace(config.data, sequence_length=33, synthetic_vocab_size=128),
        model=replace(
            config.model,
            num_layers=2,
            hidden_size=64,
            num_heads=2,
            num_kv_heads=2,
            qk_head_dim=32,
            value_head_dim=32,
            intermediate_size=128,
            vocab_size=128,
            max_seq_len=32,
            attention_backend="blocked",
            attention_degree=None,
            attention_normalization=False,
            attention_output_scaling="head_rms_norm",
            attention_head_rms_prescale="max_abs",
            qk_norm=True,
            qk_norm_type="rms_norm",
            qk_norm_sharing="per_layer",
            qk_norm_head_scale=True,
            attention_log_hinge=mode,
            attention_log_hinge_beta_neg_initial=1.0,
            attention_log_hinge_beta_pos_initial=beta_pos,
            attention_log_hinge_tau_initial=0.0,
            initialization="transformer_truncated_reference",
        ),
    )
    validate_config(config)
    rng = jax.random.PRNGKey(42)
    model = build_model(config.model, nnx.Rngs(params=rng, dropout=jax.random.fold_in(rng, 0)))
    params = nnx.state(model, nnx.Param)
    excluded = frozenset(spec.name for spec in attention_parameter_specs(config.model) if not spec.weight_decay)
    mask = attention_weight_decay_mask(params, excluded_names=excluded)

    # Check exact initial values and decay masks.
    np.testing.assert_allclose(np.asarray(params[ALPHA_NEG][...]), inverse_softplus(1.0), atol=1e-6)
    np.testing.assert_allclose(np.asarray(params[ALPHA_POS][...]), inverse_softplus(beta_pos), atol=1e-6)
    np.testing.assert_allclose(np.asarray(params[TAU][...]), 0.0, atol=1e-6)
    assert bool(mask[ALPHA_NEG].get_value()) is False
    assert bool(mask[ALPHA_POS].get_value()) is False
    assert bool(mask[TAU].get_value()) is False
    if mode == "query":
        assert np.all(np.asarray(params[QUERY_KERNEL][...]) == 0.0)
        assert bool(mask[QUERY_KERNEL].get_value()) is True
    else:
        assert QUERY_KERNEL not in params

    # Forward, backward, and full validation diagnostics.
    tokens = jnp.arange(32, dtype=jnp.int32)[None, :]
    targets = jnp.roll(tokens, -1, axis=-1)

    def loss_fn(m):
        logits = m(tokens).astype(jnp.float32)
        return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits), targets[..., None], axis=-1))

    loss, grads = nnx.value_and_grad(loss_fn)(model)
    assert np.isfinite(float(loss))
    for leaf in jax.tree_util.tree_leaves(grads):
        assert np.isfinite(np.asarray(leaf)).all()

    from types import SimpleNamespace

    graphdef, state_params = nnx.split(model, nnx.Param)
    sample = jnp.arange(33, dtype=jnp.int32)[None, :]
    state = SimpleNamespace(graphdef=graphdef, params=state_params, step=0)
    report = attention_diagnostics(state, config, sample, {"sample": "synthetic_test"})
    assert report["valid"] is True
    assert report["issues"] == []
    assert report["coefficients"]["kind"] == "log_hinge"
    assert report["coefficients"]["mode"] == mode
    assert report["coefficients"]["finite"] is True
    assert report["kernel_values"] == "row_max_shifted_log_hinge"


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_fused_gpu_matches_fp64_and_blocked_at_production_shape(dtype):
    if jax.default_backend() != "gpu":
        pytest.skip("GPU required")
    q, k, v, bn, bp, tau, do = _sample_inputs(2, 2048, 4, 64, 64, seed=31, dtype=dtype, score_scale=1.2)
    got_out, got_shift, got_grads = jax.jit(
        lambda *a: _vjp_fn(lambda *x: fused_log_hinge(*x, interpret=False), *a)
    )(q, k, v, bn, bp, tau, do)
    ref_out, ref_shift, ref_grads = jax.jit(
        lambda *a: _vjp_fn(lambda *x: log_hinge_attention(*x, backend="blocked"), *a)
    )(q, k, v, bn, bp, tau, do)

    rtol = 1e-3 if dtype == jnp.float32 else 2e-2
    atol = 1e-3 if dtype == jnp.float32 else 2e-2
    np.testing.assert_allclose(np.asarray(got_out, np.float32), np.asarray(ref_out, np.float32), rtol=rtol, atol=atol)
    np.testing.assert_allclose(
        np.asarray(got_shift, np.float32), np.asarray(ref_shift, np.float32), rtol=1e-4, atol=1e-4
    )
    for idx, (got, expected) in enumerate(zip(got_grads, ref_grads, strict=True)):
        got_f32, exp_f32 = np.asarray(got, np.float32), np.asarray(expected, np.float32)
        assert np.isfinite(got_f32).all(), f"nonfinite grad {idx}"
        rel_l2 = np.linalg.norm(got_f32 - exp_f32) / max(np.linalg.norm(exp_f32), 1e-12)
        limit = 5e-4 if dtype == jnp.float32 else (1.2e-2 if idx < 3 else 2e-3)
        assert rel_l2 < limit, f"grad {idx} rel L2 {rel_l2:.3e} >= {limit:.3e}"

    # Also verify exact host FP64 agreement on a full 128-token slice.
    q_s, k_s, v_s, bn_s, bp_s, tau_s, do_s = _sample_inputs(1, 128, 2, 64, 64, seed=37, dtype=dtype, score_scale=1.2)
    g_out, g_shift, g_grads = jax.jit(
        lambda *a: _vjp_fn(lambda *x: fused_log_hinge(*x, interpret=False), *a)
    )(q_s, k_s, v_s, bn_s, bp_s, tau_s, do_s)
    f_out, f_shift, f_grads = _numpy_fp64_reference(q_s, k_s, v_s, bn_s, bp_s, tau_s, do_s)
    rel_out = np.linalg.norm(np.asarray(g_out, np.float64) - f_out) / max(np.linalg.norm(f_out), 1e-12)
    assert rel_out < (5e-4 if dtype == jnp.float32 else 1.2e-2)
    for idx, (got, expected) in enumerate(zip(g_grads, f_grads, strict=True)):
        rel = np.linalg.norm(np.asarray(got, np.float64) - expected) / max(np.linalg.norm(expected), 1e-12)
        limit = 5e-4 if dtype == jnp.float32 else (1.2e-2 if idx < 3 else 2e-3)
        assert rel < limit, f"fp64 grad {idx} rel L2 {rel:.3e} >= {limit:.3e}"
