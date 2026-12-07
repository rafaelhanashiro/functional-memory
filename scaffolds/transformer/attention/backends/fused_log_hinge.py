"""Fused row-max-shifted log-hinge causal attention and its VJP on CUDA via Pallas/Triton.

Evaluates:

    l_ti = beta_+ softplus(s_ti - tau) + beta_- (tau - softplus(tau - s_ti))
    m_t  = max_(i<=t) l_ti    (causal row maximum, constant to differentiation)
    y_t  = sum_(i<=t) exp(l_ti - m_t) v_i

Online forward rescaling matches flash attention without its denominator. The query-tile backward
computes dQ alongside d(beta_-), d(beta_+), and d(tau) in a single causal pass. The key-tile
backward computes dK and dV. Mixed FP32/BF16 matmuls use the three-component BF16 split from
fused_unnormalized._dot so shifted weights are never rounded to a single BF16 value.
"""

from __future__ import annotations

from functools import partial
import math

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plt

from scaffolds.transformer.attention.backends.fused_unnormalized import (
    NUM_STAGES,
    NUM_WARPS,
    _dot,
    _full_shift_spec,
    _full_spec,
    _load,
    _shift_spec,
    _sigmoid_and_slope,
    _softplus,
    _spec,
    _tile_sizes,
)

TILING = {
    "forward": (64, 64, NUM_WARPS, NUM_STAGES),
    "dq": (64, 64, NUM_WARPS, NUM_STAGES),
    "dkv": (64, 32, NUM_WARPS, NUM_STAGES),
}


def _tiling(program: str, dq: int, dv: int) -> tuple[int, int, int, int]:
    if max(dq, dv) <= 64:
        return TILING[program]
    return (*_tile_sizes(dq, dv), NUM_WARPS, NUM_STAGES)


def _tile_logits(scores, causal, beta_neg, beta_pos, tau):
    s_safe = jnp.where(causal, scores, 0.0)
    u = s_safe - tau[:, None]
    sp_pos = _softplus(u)
    sp_neg = _softplus(-u)
    logits = beta_pos[:, None] * sp_pos + beta_neg[:, None] * (tau[:, None] - sp_neg)
    return logits, u, sp_pos, sp_neg


def _tile_weights_and_derivatives(scores, causal, shift, beta_neg, beta_pos, tau):
    logits, u, sp_pos, sp_neg = _tile_logits(scores, causal, beta_neg, beta_pos, tau)
    sig = _sigmoid_and_slope(u)[0]
    values = jnp.exp(jnp.where(causal, logits - shift[:, None], -jnp.inf))
    diff = beta_pos - beta_neg
    slope = beta_neg[:, None] + diff[:, None] * sig
    return values, slope, sp_pos, tau[:, None] - sp_neg, sig, diff


def _forward_kernel(
    q_ref,
    k_ref,
    v_ref,
    bn_ref,
    bp_ref,
    tau_ref,
    out_ref,
    shift_ref,
    *,
    time: int,
    dq: int,
    dv: int,
    block_q: int,
    block_k: int,
):
    qi = pl.program_id(0) * block_q + jnp.arange(block_q)
    qmask = (qi[:, None] < time) & (jnp.arange(q_ref.shape[-1])[None, :] < dq)
    q = plt.load(q_ref, mask=qmask, other=0)
    q1d = qi < time
    beta_neg = plt.load(bn_ref, mask=q1d, other=0.0)
    beta_pos = plt.load(bp_ref, mask=q1d, other=0.0)
    tau = plt.load(tau_ref, mask=q1d, other=0.0)
    inv_sqrt_d = 1.0 / math.sqrt(dq)

    initial = (
        jnp.zeros((block_q, v_ref.shape[-1]), jnp.float32),
        jnp.full((block_q,), -jnp.inf, jnp.float32),
        jnp.zeros((block_q,), jnp.bool_),
    )

    def body(tile, carry):
        output, maximum, invalid = carry
        ki = tile * block_k + jnp.arange(block_k)
        k, v = _load(k_ref, ki, dq, time), _load(v_ref, ki, dv, time)
        scores = _dot(q, k.T) * inv_sqrt_d
        causal = (qi[:, None] >= ki[None, :]) & (ki[None, :] < time) & (qi[:, None] < time)
        logits, _, _, _ = _tile_logits(scores, causal, beta_neg, beta_pos, tau)
        current = jnp.maximum(maximum, jnp.max(jnp.where(causal, logits, -jnp.inf), axis=1))
        shift = jnp.where(current == -jnp.inf, 0.0, current)
        values = jnp.exp(jnp.where(causal, logits - shift[:, None], -jnp.inf))
        invalid_entries = causal & (~jnp.isfinite(scores) | ~jnp.isfinite(logits) | ~jnp.isfinite(values))
        invalid |= jnp.max(invalid_entries.astype(jnp.int32), axis=1) != 0
        output = output * jnp.exp(maximum - shift)[:, None] + _dot(values, v)
        return output, current, invalid

    end = lax.div((pl.program_id(0) + 1) * block_q + block_k - 1, block_k)
    output, maximum, invalid = lax.fori_loop(0, end, body, initial)
    output = jnp.where(invalid[:, None], jnp.nan, output)
    plt.store(out_ref, output, mask=(qi[:, None] < time) & (jnp.arange(out_ref.shape[-1])[None, :] < dv))
    plt.store(shift_ref, jnp.where(maximum == -jnp.inf, 0.0, maximum), mask=q1d)


def _dq_kernel(
    q_ref,
    k_ref,
    v_ref,
    do_ref,
    shift_ref,
    bn_ref,
    bp_ref,
    tau_ref,
    dq_ref,
    dbn_ref,
    dbp_ref,
    dtau_ref,
    *,
    time: int,
    dq: int,
    dv: int,
    block_q: int,
    block_k: int,
):
    qi = pl.program_id(0) * block_q + jnp.arange(block_q)
    qmask = (qi[:, None] < time) & (jnp.arange(q_ref.shape[-1])[None, :] < dq)
    vmask = (qi[:, None] < time) & (jnp.arange(do_ref.shape[-1])[None, :] < dv)
    q1d = qi < time
    q = plt.load(q_ref, mask=qmask, other=0)
    do = plt.load(do_ref, mask=vmask, other=0)
    shift = plt.load(shift_ref, mask=q1d, other=0.0)
    beta_neg = plt.load(bn_ref, mask=q1d, other=0.0)
    beta_pos = plt.load(bp_ref, mask=q1d, other=0.0)
    tau = plt.load(tau_ref, mask=q1d, other=0.0)
    diff = beta_pos - beta_neg
    inv_sqrt_d = 1.0 / math.sqrt(dq)

    def body(tile, carry):
        grad_q, grad_bn, grad_bp, grad_tau = carry
        ki = tile * block_k + jnp.arange(block_k)
        k, v = _load(k_ref, ki, dq, time), _load(v_ref, ki, dv, time)
        scores = _dot(q, k.T) * inv_sqrt_d
        causal = (qi[:, None] >= ki[None, :]) & (ki[None, :] < time) & (qi[:, None] < time)
        values, slope, sp_pos, d_bn_term, sig, diff_local = _tile_weights_and_derivatives(
            scores, causal, shift, beta_neg, beta_pos, tau
        )
        dp = _dot(do, v.T)
        dlog = jnp.where(causal, dp * values, 0.0)
        ds = dlog * slope
        grad_q = grad_q + _dot(ds, k) * inv_sqrt_d
        grad_bn = grad_bn + jnp.sum(dlog * d_bn_term, axis=1)
        grad_bp = grad_bp + jnp.sum(dlog * sp_pos, axis=1)
        grad_tau = grad_tau - diff_local * jnp.sum(dlog * sig, axis=1)
        return grad_q, grad_bn, grad_bp, grad_tau

    end = lax.div((pl.program_id(0) + 1) * block_q + block_k - 1, block_k)
    zeros_1d = jnp.zeros((block_q,), jnp.float32)
    grad_q, grad_bn, grad_bp, grad_tau = lax.fori_loop(
        0, end, body, (jnp.zeros(q_ref.shape, jnp.float32), zeros_1d, zeros_1d, zeros_1d)
    )
    plt.store(dq_ref, grad_q.astype(dq_ref.dtype), mask=qmask)
    plt.store(dbn_ref, grad_bn, mask=q1d)
    plt.store(dbp_ref, grad_bp, mask=q1d)
    plt.store(dtau_ref, grad_tau, mask=q1d)


def _dkv_kernel(
    q_ref,
    k_ref,
    v_ref,
    do_ref,
    shift_ref,
    bn_ref,
    bp_ref,
    tau_ref,
    dk_ref,
    dv_ref,
    *,
    time: int,
    dq: int,
    dv: int,
    block_q: int,
    block_k: int,
):
    ki = pl.program_id(0) * block_k + jnp.arange(block_k)
    kmask = (ki[:, None] < time) & (jnp.arange(k_ref.shape[-1])[None, :] < dq)
    vmask = (ki[:, None] < time) & (jnp.arange(v_ref.shape[-1])[None, :] < dv)
    k = plt.load(k_ref, mask=kmask, other=0)
    v = plt.load(v_ref, mask=vmask, other=0)
    inv_sqrt_d = 1.0 / math.sqrt(dq)

    def body(tile, carry):
        grad_k, grad_v = carry
        qi = tile * block_q + jnp.arange(block_q)
        q1d = qi < time
        q = _load(q_ref, qi, dq, time)
        do = _load(do_ref, qi, dv, time)
        shift = plt.load(shift_ref.at[qi], mask=q1d, other=0.0)
        beta_neg = plt.load(bn_ref.at[qi], mask=q1d, other=0.0)
        beta_pos = plt.load(bp_ref.at[qi], mask=q1d, other=0.0)
        tau = plt.load(tau_ref.at[qi], mask=q1d, other=0.0)
        scores = _dot(q, k.T) * inv_sqrt_d
        causal = (qi[:, None] >= ki[None, :]) & (qi[:, None] < time) & (ki[None, :] < time)
        values, slope, _, _, _, _ = _tile_weights_and_derivatives(
            scores, causal, shift, beta_neg, beta_pos, tau
        )
        grad_v = grad_v + _dot(values.T, do)
        dp = _dot(do, v.T)
        dlog = jnp.where(causal, dp * values, 0.0)
        ds = dlog * slope
        grad_k = grad_k + _dot(ds.T, q) * inv_sqrt_d
        return grad_k, grad_v

    start = lax.div(pl.program_id(0) * block_k, block_q)
    grad_k, grad_v = lax.fori_loop(
        start,
        pl.cdiv(time, block_q),
        body,
        (jnp.zeros(k_ref.shape, jnp.float32), jnp.zeros(v_ref.shape, jnp.float32)),
    )
    plt.store(dk_ref, grad_k.astype(dk_ref.dtype), mask=kmask)
    plt.store(dv_ref, grad_v.astype(dv_ref.dtype), mask=vmask)


def _forward(q, k, v, beta_neg, beta_pos, tau, *, interpret: bool = False):
    batch, time, heads, dq = q.shape
    dv = v.shape[-1]
    bq, bk, warps, stages = _tiling("forward", dq, dv)
    return pl.pallas_call(
        partial(_forward_kernel, time=time, dq=dq, dv=dv, block_q=bq, block_k=bk),
        out_shape=(jax.ShapeDtypeStruct(v.shape, jnp.float32), jax.ShapeDtypeStruct(q.shape[:3], jnp.float32)),
        grid=(pl.cdiv(time, bq), batch, heads),
        in_specs=(
            _spec(bq, dq),
            _full_spec(time, dq),
            _full_spec(time, dv),
            _shift_spec(bq),
            _shift_spec(bq),
            _shift_spec(bq),
        ),
        out_specs=(_spec(bq, dv), _shift_spec(bq)),
        compiler_params=plt.CompilerParams(num_warps=warps, num_stages=stages),
        interpret=interpret,
        name="log_hinge_unnormalized_forward",
    )(q, k, v, beta_neg, beta_pos, tau)


@partial(jax.custom_vjp, nondiff_argnums=(6,))
def _attention(q, k, v, beta_neg, beta_pos, tau, interpret: bool = False):
    output, shift = _forward(q, k, v, beta_neg, beta_pos, tau, interpret=interpret)
    return output.astype(v.dtype), shift


def _attention_fwd(q, k, v, beta_neg, beta_pos, tau, interpret: bool = False):
    output, shift = _forward(q, k, v, beta_neg, beta_pos, tau, interpret=interpret)
    return (output.astype(v.dtype), shift), (q, k, v, shift, beta_neg, beta_pos, tau)


def _attention_bwd(interpret: bool, residuals, cotangents):
    q, k, v, shift, beta_neg, beta_pos, tau = residuals
    do, _ = cotangents
    batch, time, heads, dq = q.shape
    dv = v.shape[-1]
    bq_q, bk_q, warps_q, stages_q = _tiling("dq", dq, dv)
    scalar_shape = jax.ShapeDtypeStruct(q.shape[:3], jnp.float32)
    grad_q, grad_bn, grad_bp, grad_tau = pl.pallas_call(
        partial(_dq_kernel, time=time, dq=dq, dv=dv, block_q=bq_q, block_k=bk_q),
        out_shape=(jax.ShapeDtypeStruct(q.shape, q.dtype), scalar_shape, scalar_shape, scalar_shape),
        grid=(pl.cdiv(time, bq_q), batch, heads),
        in_specs=(
            _spec(bq_q, dq),
            _full_spec(time, dq),
            _full_spec(time, dv),
            _spec(bq_q, dv),
            _shift_spec(bq_q),
            _shift_spec(bq_q),
            _shift_spec(bq_q),
            _shift_spec(bq_q),
        ),
        out_specs=(_spec(bq_q, dq), _shift_spec(bq_q), _shift_spec(bq_q), _shift_spec(bq_q)),
        compiler_params=plt.CompilerParams(num_warps=warps_q, num_stages=stages_q),
        interpret=interpret,
        name="log_hinge_unnormalized_dq",
    )(q, k, v, do, shift, beta_neg, beta_pos, tau)
    bq_k, bk_k, warps_k, stages_k = _tiling("dkv", dq, dv)
    grad_k, grad_v = pl.pallas_call(
        partial(_dkv_kernel, time=time, dq=dq, dv=dv, block_q=bq_k, block_k=bk_k),
        out_shape=(jax.ShapeDtypeStruct(k.shape, k.dtype), jax.ShapeDtypeStruct(v.shape, v.dtype)),
        grid=(pl.cdiv(time, bk_k), batch, heads),
        in_specs=(
            _full_spec(time, dq),
            _spec(bk_k, dq),
            _spec(bk_k, dv),
            _full_spec(time, dv),
            _full_shift_spec(time),
            _full_shift_spec(time),
            _full_shift_spec(time),
            _full_shift_spec(time),
        ),
        out_specs=(_spec(bk_k, dq), _spec(bk_k, dv)),
        compiler_params=plt.CompilerParams(num_warps=warps_k, num_stages=stages_k),
        interpret=interpret,
        name="log_hinge_unnormalized_dkv",
    )(q, k, v, do, shift, beta_neg, beta_pos, tau)
    return grad_q, grad_k, grad_v, grad_bn, grad_bp, grad_tau


_attention.defvjp(_attention_fwd, _attention_bwd)


def fused_log_hinge(q, k, v, beta_neg, beta_pos, tau, *, interpret: bool = False):
    """Fused row-max-shifted log-hinge causal attention returning (output, stopped_shift)."""
    output, shift = _attention(q, k, v, beta_neg, beta_pos, tau, interpret)
    return output, lax.stop_gradient(shift)
