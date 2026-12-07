"""Three-parameter monotone log-hinge score kernel for unnormalized dot-product attention.

For causal query t, key i <= t, head h, and score s_ti = q_t . k_i / sqrt(d_K) (after QK
normalization, head scale, and RoPE):

    l_ti = beta_- s_ti + (beta_+ - beta_-) softplus(s_ti - tau)
         = beta_+ softplus(s_ti - tau) + beta_- (tau - softplus(tau - s_ti))

with strictly positive slopes beta_- = softplus(alpha_-) and beta_+ = softplus(alpha_+), and
threshold tau. The symmetric form avoids cancellation at both large positive and large negative
scores. Each causal row is shifted by its running maximum m_t = max_(i<=t) l_ti (a constant to
differentiation):

    y_t = sum_(i<=t) exp(l_ti - m_t) v_i

and returns (y_t, m_t) for max-abs head RMSNorm, which compensates its epsilon by e^(-2 m_t).
At (beta_-, beta_+, tau) = (1, 1, 0) the kernel is exact exp(s); at (1, 2, 0) it is exact
e^s (1 + e^s) = e^s + e^(2s).

In static mode each layer and head owns three FP32 scalars (alpha_-, alpha_+, tau), exempt from
weight decay. In query mode each layer and head adds a width-scaled linear projection
Delta(x_t) = (x_t W) / sqrt(hidden_size) from the pre-attention RMSNorm activation x_t, with W
initialized to zero and decayed under AdamW.
"""

from __future__ import annotations

import math

import jax
from jax import lax
import jax.numpy as jnp

MODES = ("none", "fixed", "static", "query")
ALPHA_NEG = "log_hinge_alpha_neg"
ALPHA_POS = "log_hinge_alpha_pos"
TAU = "log_hinge_tau"
QUERY_KERNEL = "log_hinge_query_kernel"
STATIC_PARAMETERS = (ALPHA_NEG, ALPHA_POS, TAU)
QUERY_PARAMETERS = (ALPHA_NEG, ALPHA_POS, TAU, QUERY_KERNEL)
ALL_PARAMETERS = QUERY_PARAMETERS
KERNEL_NAMES = {
    "fixed": "fixed_log_hinge_unnormalized",
    "static": "log_hinge_unnormalized",
    "query": "query_log_hinge_unnormalized",
}


def parameter_names(mode: str) -> tuple[str, ...]:
    if mode == "static":
        return STATIC_PARAMETERS
    if mode == "query":
        return QUERY_PARAMETERS
    if mode in ("none", "fixed"):
        return ()
    raise ValueError(f"Unknown log-hinge attention mode: {mode!r}")


def inverse_softplus(beta: float) -> float:
    """Real alpha with softplus(alpha) = beta for any finite beta > 0."""
    if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"Log-hinge slopes must be finite and strictly positive, got {beta!r}")
    beta = float(beta)
    return beta + math.log(-math.expm1(-beta))


def parameter_specs(
    *,
    hidden_size: int,
    mode: str,
    beta_neg_initial: float,
    beta_pos_initial: float,
    tau_initial: float,
):
    """Per-head FP32 log-hinge biases (decay-exempt) and, for query mode, zero-initialized kernel."""
    from scaffolds.transformer.attention.parameters import AttentionParameterSpec

    if mode not in ("fixed", "static", "query"):
        raise ValueError(f"Log-hinge parameters require mode 'fixed', 'static' or 'query', got {mode!r}")
    alpha_neg = inverse_softplus(beta_neg_initial)
    alpha_pos = inverse_softplus(beta_pos_initial)
    if isinstance(tau_initial, bool) or not isinstance(tau_initial, (int, float)) or not math.isfinite(tau_initial):
        raise ValueError(f"Log-hinge tau_initial must be finite, got {tau_initial!r}")
    if mode == "fixed":
        return ()
    specs = (
        AttentionParameterSpec(ALPHA_NEG, ALPHA_NEG, (alpha_neg,), "per_head", weight_decay=False),
        AttentionParameterSpec(ALPHA_POS, ALPHA_POS, (alpha_pos,), "per_head", weight_decay=False),
        AttentionParameterSpec(TAU, TAU, (float(tau_initial),), "per_head", weight_decay=False),
    )
    if mode == "query":
        specs += (
            AttentionParameterSpec(
                QUERY_KERNEL,
                QUERY_KERNEL,
                (0.0,) * (hidden_size * 3),
                "per_head",
                weight_decay=True,
                initial_shape=(hidden_size, 3),
            ),
        )
    return specs


def softplus_stable(x: jax.Array) -> jax.Array:
    """Overflow-free softplus: max(x, 0) + log1p(exp(-|x|))."""
    return jnp.maximum(x, 0.0) + jnp.log1p(jnp.exp(-jnp.abs(x)))


def log_hinge_logits(
    scores: jax.Array,
    beta_neg: jax.Array,
    beta_pos: jax.Array,
    tau: jax.Array,
) -> jax.Array:
    """Cancellation-free log weight beta_+ softplus(s - tau) + beta_- (tau - softplus(tau - s))."""
    u = scores - tau
    return beta_pos * softplus_stable(u) + beta_neg * (tau - softplus_stable(-u))


def project_parameters(
    x: jax.Array,
    parameters: dict[str, jax.Array | None],
    mode: str,
    *,
    num_heads: int | None = None,
    beta_neg_initial: float | None = None,
    beta_pos_initial: float | None = None,
    tau_initial: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Produce FP32 per-query [B, T, H] tensors (beta_neg, beta_pos, tau) from model parameters."""
    batch, seq_len, hidden = x.shape
    if mode == "fixed":
        if any(value is not None for value in parameters.values()):
            raise ValueError("Fixed log-hinge attention does not take trainable log-hinge parameters")
        if num_heads is None or beta_neg_initial is None or beta_pos_initial is None or tau_initial is None:
            raise ValueError("Fixed log-hinge attention requires num_heads and initial (beta_neg, beta_pos, tau)")
        shape = (batch, seq_len, num_heads)
        return (
            jnp.full(shape, float(beta_neg_initial), dtype=jnp.float32),
            jnp.full(shape, float(beta_pos_initial), dtype=jnp.float32),
            jnp.full(shape, float(tau_initial), dtype=jnp.float32),
        )
    alpha_neg_bias = parameters[ALPHA_NEG]
    alpha_pos_bias = parameters[ALPHA_POS]
    tau_bias = parameters[TAU]
    if alpha_neg_bias is None or alpha_pos_bias is None or tau_bias is None:
        raise ValueError("Log-hinge attention requires alpha_neg, alpha_pos, and tau parameters")
    heads = alpha_neg_bias.shape[0]
    if mode == "static":
        if parameters.get(QUERY_KERNEL) is not None:
            raise ValueError("Static log-hinge attention does not take log_hinge_query_kernel")
        beta_neg = jax.nn.softplus(alpha_neg_bias.astype(jnp.float32)[:, 0])
        beta_pos = jax.nn.softplus(alpha_pos_bias.astype(jnp.float32)[:, 0])
        tau = tau_bias.astype(jnp.float32)[:, 0]
        shape = (batch, seq_len, heads)
        return (
            jnp.broadcast_to(beta_neg[None, None, :], shape),
            jnp.broadcast_to(beta_pos[None, None, :], shape),
            jnp.broadcast_to(tau[None, None, :], shape),
        )
    if mode != "query":
        raise ValueError(f"Unknown log-hinge attention mode: {mode!r}")
    query_kernel = parameters.get(QUERY_KERNEL)
    if query_kernel is None:
        raise ValueError("Query log-hinge attention requires log_hinge_query_kernel")
    scale = 1.0 / math.sqrt(hidden)
    delta = jnp.einsum(
        "btd,hdj->bthj",
        x.astype(jnp.float32),
        query_kernel.astype(jnp.float32),
        precision=lax.Precision.HIGHEST,
    ) * scale
    alpha_neg = alpha_neg_bias[None, None, :, 0].astype(jnp.float32) + delta[..., 0]
    alpha_pos = alpha_pos_bias[None, None, :, 0].astype(jnp.float32) + delta[..., 1]
    tau = tau_bias[None, None, :, 0].astype(jnp.float32) + delta[..., 2]
    return jax.nn.softplus(alpha_neg), jax.nn.softplus(alpha_pos), tau


def _parameter_statistics(beta_neg: jax.Array, beta_pos: jax.Array, tau: jax.Array) -> dict[str, jax.Array]:
    stats = {}
    for name, values in (("beta_neg", beta_neg), ("beta_pos", beta_pos), ("tau", tau)):
        stopped = lax.stop_gradient(values.astype(jnp.float32))
        for stat_name, reducer in (("mean", jnp.mean), ("std", jnp.std), ("min", jnp.min), ("max", jnp.max)):
            stats[f"log_hinge_{name}_{stat_name}"] = reducer(stopped, axis=(0, 1))
    return stats


def _reference(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    beta_neg: jax.Array,
    beta_pos: jax.Array,
    tau: jax.Array,
    return_diagnostics: bool,
):
    """Blocked causal reference returning ((output, shift), stats?) with FP32 internal arithmetic."""
    batch, time, heads, width = q.shape
    block = min(32, time)
    positions = jnp.arange(time)
    inv_sqrt_d = 1.0 / math.sqrt(width)

    def rows(block_index):
        query_positions = block * block_index + jnp.arange(block)
        index = jnp.minimum(query_positions, time - 1)
        scores = jnp.einsum(
            "bqhd,bkhd->bhqk",
            q[:, index],
            k,
            preferred_element_type=jnp.float32,
            precision=lax.Precision.HIGHEST,
        ) * inv_sqrt_d
        causal = positions[None, None, None, :] <= index[None, None, :, None]
        s_safe = jnp.where(causal, scores, 0.0)
        bn = beta_neg[:, index].swapaxes(1, 2)[..., None]
        bp = beta_pos[:, index].swapaxes(1, 2)[..., None]
        t_val = tau[:, index].swapaxes(1, 2)[..., None]
        logits = log_hinge_logits(s_safe, bn, bp, t_val)
        shift = lax.stop_gradient(jnp.max(jnp.where(causal, logits, -jnp.inf), axis=-1))
        weights = jnp.exp(jnp.where(causal, logits - shift[..., None], -jnp.inf))
        output = jnp.einsum(
            "bhqk,bkhd->bqhd",
            weights,
            v.astype(jnp.float32),
            precision=lax.Precision.HIGHEST,
        ).astype(v.dtype)
        outputs = (output, shift.swapaxes(1, 2))
        if not return_diagnostics:
            return outputs
        actual = query_positions < time
        measured = actual[None, None, :, None] & causal
        weight_sums = weights.sum(axis=-1)
        min_measured = lambda arr, mask: jnp.min(jnp.where(mask, arr, jnp.inf))
        max_measured = lambda arr, mask: jnp.max(jnp.where(mask, arr, -jnp.inf))
        stats = {
            "score_min": min_measured(scores, measured),
            "score_max": max_measured(scores, measured),
            "kernel_min": min_measured(weights, measured),
            "kernel_max": max_measured(weights, measured),
            "weight_sum_min": min_measured(weight_sums, actual),
            "weight_sum_max": max_measured(weight_sums, actual),
            "exp_shift_min": min_measured(shift, actual),
            "exp_shift_max": max_measured(shift, actual),
            "invalid_score_count": jnp.sum(measured & ~jnp.isfinite(scores)),
            "invalid_kernel_count": jnp.sum(measured & (~jnp.isfinite(logits) | ~jnp.isfinite(weights))),
            "invalid_weight_sum_count": jnp.sum(actual & ~jnp.isfinite(weight_sums)),
            "invalid_output_count": jnp.sum(actual[None, :, None, None] & ~jnp.isfinite(output)),
            "causal_entry_count": jnp.sum(measured) * batch * heads,
            "negative_weight_count": jnp.sum(measured & (weights < 0.0)),
        }
        return outputs, stats

    result = lax.map(rows, jnp.arange((time + block - 1) // block))
    if return_diagnostics:
        result, stats = result

    def flatten(arr):
        return arr.swapaxes(0, 1).reshape(batch, -1, *arr.shape[3:])[:, :time]

    output = tuple(flatten(arr) for arr in result)
    if not return_diagnostics:
        return output
    stats = {
        name: (
            values.min() if name.endswith("_min")
            else values.max() if name.endswith("_max")
            else values.sum()
        )
        for name, values in stats.items()
    }
    stats["min_abs_weight_sum"] = stats["weight_sum_min"]
    stats["negative_kernel_count"] = stats["negative_weight_count"]
    stats["negative_weight_fraction"] = stats["negative_weight_count"] / stats["causal_entry_count"]
    stats["negative_kernel_fraction"] = stats["negative_weight_fraction"]
    stats["cancellation_ratio_mean"] = stats["cancellation_ratio_max"] = jnp.float32(1.0)
    stats.update(_parameter_statistics(beta_neg, beta_pos, tau))
    return output, lax.stop_gradient(stats)


def log_hinge_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    beta_neg: jax.Array,
    beta_pos: jax.Array,
    tau: jax.Array,
    *,
    backend: str = "blocked",
    return_diagnostics: bool = False,
):
    """Row-max-shifted unnormalized log-hinge causal attention; returns (output, shift)."""
    if (
        q.ndim != 4 or q.shape != k.shape or v.ndim != 4 or v.shape[:3] != q.shape[:3]
        or min(*q.shape, v.shape[-1]) <= 0
        or beta_neg.shape != q.shape[:3] or beta_pos.shape != q.shape[:3] or tau.shape != q.shape[:3]
    ):
        raise ValueError("Expected Q/K/V [B,T,H,D] and FP32 beta_neg, beta_pos, tau [B,T,H]")
    if (
        q.dtype != k.dtype or q.dtype != v.dtype or q.dtype not in (jnp.float32, jnp.bfloat16)
        or beta_neg.dtype != jnp.float32 or beta_pos.dtype != jnp.float32 or tau.dtype != jnp.float32
    ):
        raise ValueError("Log-hinge attention requires BF16 or FP32 Q/K/V and FP32 parameters")
    if backend == "blocked":
        return _reference(q, k, v, beta_neg, beta_pos, tau, return_diagnostics)
    if backend != "fused" or max(q.shape[-1], v.shape[-1]) > 128:
        raise ValueError("Log-hinge attention uses blocked or fused backend (head width <= 128)")
    from scaffolds.transformer.attention.backends.fused_log_hinge import fused_log_hinge

    output = fused_log_hinge(q, k, v, beta_neg, beta_pos, tau)
    if not return_diagnostics:
        return output
    _, stats = _reference(q, k, v, beta_neg, beta_pos, tau, True)
    return output, stats
