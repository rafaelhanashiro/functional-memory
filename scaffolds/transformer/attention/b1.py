"""B1 causal attention and its single-band and gated softmax controls.

For u = relu(1 + (s - max(s))/R), B1 mixes u**8 and u with signed affine
coefficients of the current token. Each power is divided by its own L2 norm
over the visible keys. The controls drop the linear band or apply a positive
scalar gate to ordinary softmax. All three default to FP32 causal strips.
Full B1 can also use the fused GPU kernel.
"""

from functools import partial
import math

import jax
import jax.numpy as jnp

from scaffolds.transformer.attention.backends.reference import QUERY_BLOCK_SIZE, STRIP_SIZE, _exact_upcast

EPSILON = 1e-6
FUSED_PRECISION = "split"
FORECAST_PRECISION = "ieee"
MODES = ("degree8", "full", "gated_softmax")


def _unit(power):
    return power * jax.lax.rsqrt(jnp.sum(jnp.square(power), axis=-1, keepdims=True) + EPSILON)


def _block(q, k, v, coefficients, radius, start, *, mode, measure=False):
    """Queries starting at start, against a key prefix (training) or all keys (diagnostics)."""
    positions = start + jnp.arange(q.shape[1])
    causal = jnp.arange(k.shape[1])[None, :] <= positions[:, None]
    scores = jnp.einsum("bqhd,bkhd->bhqk", q, k, precision=jax.lax.Precision.HIGHEST) / math.sqrt(q.shape[-1])
    # The maximum moves the cutoff. Keep its gradient, and keep masking sentinels
    # out of the division, including its backward with respect to a learned R.
    maximum = jnp.max(jnp.where(causal, scores, -jnp.inf), axis=-1, keepdims=True)
    delta = jnp.where(causal, scores - maximum, 0.)
    if mode == "gated_softmax":
        kernel = jnp.where(causal, jnp.exp(delta), 0.)
        denominator = jnp.sum(kernel, axis=-1, keepdims=True)
        weights = kernel / denominator
    else:
        u = jnp.where(causal, jax.nn.relu(1. + delta / radius[None, :, None, None]), 0.)
        a = jnp.swapaxes(coefficients, 1, 2)
        kernel = a[..., :1] * _unit(u ** 8)
        if mode == "full":
            kernel = kernel + a[..., 1:] * _unit(u)
        weights = kernel

    invalid_score = causal & ~jnp.isfinite(scores)
    invalid_kernel = causal & ~jnp.isfinite(kernel)
    if not measure:
        output = jnp.einsum("bhqk,bkhd->bqhd", weights, v, precision=jax.lax.Precision.HIGHEST)
        if mode == "gated_softmax":
            output = output * coefficients
        # In particular a causal score of -inf cannot silently leave the support.
        invalid = jnp.any(invalid_score | invalid_kernel, axis=-1)
        return jnp.where(jnp.swapaxes(invalid, 1, 2)[..., None], jnp.nan, output)

    actual = positions < k.shape[1]
    measured = causal & actual[:, None]
    stats = {
        "score_min": jnp.min(jnp.where(measured, scores, jnp.inf)),
        "score_max": jnp.max(jnp.where(measured, scores, -jnp.inf)),
        "kernel_min": jnp.min(jnp.where(measured, kernel, jnp.inf)),
        "kernel_max": jnp.max(jnp.where(measured, kernel, -jnp.inf)),
        "invalid_score_count": jnp.sum(measured & invalid_score),
        "invalid_kernel_count": jnp.sum(measured & invalid_kernel),
    }
    if mode == "gated_softmax":
        name, totals = "normalizer", denominator[..., 0]
        invalid_sum = ~jnp.isfinite(totals) | (totals <= 0)
    else:
        name, totals = "weight_sum", jnp.sum(kernel, axis=-1)
        invalid_sum = ~jnp.isfinite(totals)
        active = jnp.sum(measured & (u > 0), axis=-1)
        stats.update(negative_weight_count=jnp.sum(measured & (weights < 0)),
                     active_count=jnp.sum(active, axis=(0, 2)),
                     singleton_count=jnp.sum(active == 1, axis=(0, 2)))
    stats[name + "_min"] = jnp.min(jnp.where(actual, totals, jnp.inf))
    stats[name + "_max"] = jnp.max(jnp.where(actual, totals, -jnp.inf))
    stats["invalid_" + name + "_count"] = jnp.sum(actual & invalid_sum)
    return stats


def _diagnostics(q, k, coefficients, radius, output, mode):
    """Measure the same weights on the blocked backend's 128-query scan."""
    batch, time, heads, _ = q.shape
    size = min(time, QUERY_BLOCK_SIZE)
    blocks = math.ceil(time / size)

    def split(x):
        padded = jnp.pad(x, ((0, 0), (0, blocks * size - time), (0, 0), (0, 0)))
        return jnp.swapaxes(padded.reshape(batch, blocks, size, heads, -1), 0, 1)

    def measure(_, inputs):
        queries, a, start = inputs
        return None, _block(_exact_upcast(queries, jnp.float32), k, None, a, radius, start,
                            mode=mode, measure=True)

    _, results = jax.lax.scan(measure, None, (split(q), split(coefficients), jnp.arange(blocks) * size))
    stats = {name: (jnp.min if name.endswith("_min") else jnp.max if name.endswith("_max") else jnp.sum)(
        values, axis=0) for name, values in results.items()}
    stats["invalid_output_count"] = jnp.sum(~jnp.isfinite(output))
    stats["b1_output_rms"] = jnp.sqrt(jnp.mean(jnp.square(output), axis=(0, 1, 3)))
    for suffix, reduce in (("mean", jnp.mean), ("std", jnp.std), ("min", jnp.min), ("max", jnp.max)):
        stats["b1_coefficient_" + suffix] = reduce(coefficients, axis=(0, 1))
    if mode != "gated_softmax":
        pairs = batch * time * (time + 1) // 2
        stats["negative_weight_fraction"] = stats.pop("negative_weight_count") / (pairs * heads)
        stats["b1_active_fraction"] = stats.pop("active_count") / pairs
        stats["b1_singleton_fraction"] = stats.pop("singleton_count") / (batch * time)
        stats["b1_cutoff"] = radius
    return jax.lax.stop_gradient(stats)


def attention(q, k, v, x, *, mode, cutoff, b1_kernel, b1_bias, b1_cutoff_bias=None,
              return_diagnostics=False, strip_size=STRIP_SIZE, fused_precision=None, bf16_cotangent=False):
    """Attend in FP32 on [batch,time,heads,channels] Q/K/V and the pre-attention RMSNorm output x.

    The learned cutoff uses b1_cutoff_bias, with cutoff recording only its starting value.
    Without that bias, cutoff is fixed. The softmax control has neither.
    Only an explicit fused_precision selects the full B1 GPU implementation.
    bf16_cotangent is for a model that casts the result to BF16 before use.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown B1 mode: {mode!r}")
    if q.ndim != 4 or k.shape != q.shape or v.ndim != 4 or v.shape[:3] != q.shape[:3]:
        raise ValueError("B1 requires matching [batch,time,heads,channels] operands with equal Q/K widths")
    heads = q.shape[2]
    bands = 2 if mode == "full" else 1
    if (x.ndim != 3 or x.shape[:2] != q.shape[:2] or b1_kernel.shape != (heads, x.shape[-1], bands)
            or b1_bias.shape != (heads, bands)):
        raise ValueError("B1 expects x [batch,time,d], kernel [heads,d,bands] and bias [heads,bands]")
    if mode == "gated_softmax":
        if cutoff is not None or b1_cutoff_bias is not None:
            raise ValueError("Gated softmax has no cutoff")
        radius = None
    elif cutoff is None or not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("B1 needs a positive finite cutoff")
    elif b1_cutoff_bias is None:
        radius = jnp.full((heads,), cutoff, jnp.float32)
    else:
        if b1_cutoff_bias.shape != (heads, 1):
            raise ValueError("The B1 cutoff bias must have shape [heads,1]")
        raw = b1_cutoff_bias[:, 0].astype(jnp.float32)
        radius = jnp.where(jnp.isfinite(raw), jax.nn.softplus(raw) + EPSILON, jnp.nan)

    projected = jnp.einsum("btd,hdm->bthm", _exact_upcast(x, jnp.float32), b1_kernel.astype(jnp.float32),
                           precision=jax.lax.Precision.HIGHEST)
    coefficients = b1_bias.astype(jnp.float32) + projected / math.sqrt(x.shape[-1])
    if mode == "gated_softmax":
        coefficients = jnp.where(jnp.isfinite(coefficients), jax.nn.softplus(coefficients), jnp.nan)

    if fused_precision is not None:
        if mode != "full":
            raise ValueError("Only full B1 supports fused attention")
        from scaffolds.transformer.attention.backends import fused_b1

        output = fused_b1.attention(q, k, v, coefficients, radius, precision=fused_precision,
                                    bf16_cotangent=bf16_cotangent)
    else:
        output = _strips(q, k, v, coefficients, radius, mode, strip_size)
    if return_diagnostics:
        return output, _diagnostics(q, _exact_upcast(k, jnp.float32), coefficients, radius, output, mode)
    return output


def _strips(q, k, v, coefficients, radius, mode, strip_size):
    time = q.shape[1]
    # K and V are upcast once, so contributions to their gradients from different
    # query strips add in FP32 before rounding once to the original dtype.
    k, v = _exact_upcast(k, jnp.float32), _exact_upcast(v, jnp.float32)

    def strip(q, k, v, a, radius, *, start, end):
        return _block(_exact_upcast(q[:, start:end], jnp.float32), k[:, :end], v[:, :end],
                      a[:, start:end], radius, start, mode=mode)

    # Slice inside each rematerialized strip so layers do not retain the scores
    # or multiple copies of key prefixes for the backward.
    outputs = [jax.checkpoint(partial(strip, start=i, end=min(i + strip_size, time)))(
        q, k, v, coefficients, radius) for i in range(0, time, strip_size)]
    return jnp.concatenate(outputs, axis=1)
