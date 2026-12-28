"""Causal two-band Basis Expansion Attention with masked keys.

Q already includes its learned head scale. The compact cutoff radius is one.
The caller applies output HeadRMSNorm to exp_hrms, after the weighted sum.
No score or coefficient depends on the sequence length.
"""
import math

import jax
import jax.numpy as jnp

TWO_BAND = ("tpa_l1", "tpa_l2", "tpa_geom", "mos", "exp_l2", "exp_geom")
MECHANISMS = ("softmax", "exp_hrms") + TWO_BAND


def _validate(q, k, v, valid, mechanism, coefficients, theta):
    if mechanism not in MECHANISMS:
        raise ValueError(f"Unknown attention mechanism {mechanism!r}")
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or min(q.shape) < 1:
        raise ValueError("BEA needs matching [batch,time,heads,channels] queries, keys and values")
    if valid.shape != q.shape[:2] or valid.dtype != jnp.bool_:
        raise ValueError("BEA needs boolean valid keys [batch,time]")
    if mechanism in TWO_BAND:
        if coefficients is None or coefficients.shape != (*q.shape[:3], 2):
            raise ValueError("Two-band BEA needs signed coefficients [batch,time,heads,2]")
    elif coefficients is not None:
        raise ValueError("Baselines have no signed coefficients")
    if mechanism.endswith("_geom"):
        if theta is None or theta.shape != (q.shape[2], 2):
            raise ValueError("Geometric normalization needs theta [heads,2]")
    elif theta is not None:
        raise ValueError("Only geometric normalization uses theta")


def _strip(q, k, v, valid, mechanism, coefficients, theta, start, end):
    q = q[:, start:end].astype(jnp.float32)
    score = jnp.einsum("bthd,bshd->bhts", q, k[:, :end], precision="highest") / math.sqrt(q.shape[-1])
    causal = jnp.arange(start, end)[:, None] >= jnp.arange(end)
    visible = causal & valid[:, None, None, :end]
    maximum = jnp.max(jnp.where(visible, score, -jnp.inf), axis=-1, keepdims=True)
    # No finite sentinel may contribute to a max tie or advance the cutoff.
    maximum = jnp.where(jnp.any(visible, axis=-1, keepdims=True), maximum, 0.)
    if not mechanism.startswith("tpa_"):
        maximum = jax.lax.stop_gradient(maximum)
    gap = jnp.where(visible, score - maximum, -jnp.inf)
    def total(x):
        value = jnp.sum(x, axis=-1, keepdims=True)
        return jnp.where(value == 0., 1., value)

    def normalize(phi, band):
        # Every nonempty row has a unit maximum. Guard only empty rows, before
        # applying sqrt/log, so their outputs and derivatives are exactly zero.
        l1 = total(phi)
        if mechanism.endswith("_l2"):
            return phi * jax.lax.rsqrt(total(phi**2))
        if mechanism.endswith("_geom"):
            alpha = jax.nn.sigmoid(4. * theta[:, band].astype(jnp.float32))[None, :, None, None]
            l2 = jnp.sqrt(total(phi**2))
            return phi / (l1 ** (1. - alpha) * l2 ** alpha)
        return phi / l1

    if mechanism in TWO_BAND:
        a = jnp.swapaxes(coefficients[:, start:end].astype(jnp.float32), 1, 2)
        if not mechanism.startswith("tpa_"):
            sharp, broad = jnp.exp(8. * gap), jnp.exp(gap)
        else:
            broad = jax.nn.relu(1. + gap)
            sharp = broad ** 8
        weights = a[..., :1] * normalize(sharp, 0) + a[..., 1:] * normalize(broad, 1)
    else:
        weights = jnp.exp(gap)
        if mechanism == "softmax":
            weights = normalize(weights, 0)
    out = jnp.einsum("bhts,bshd->bthd", weights, v[:, :end], precision="highest")
    bad = jnp.any(visible & ~jnp.isfinite(score), axis=-1)
    return jnp.where(jnp.swapaxes(bad, 1, 2)[..., None], jnp.nan, out)


def attend_reference(q, k, v, valid, mechanism, coefficients=None, theta=None):
    """FP32 strip arithmetic, accumulating K/V gradients once before dtype conversion."""
    _validate(q, k, v, valid, mechanism, coefficients, theta)
    time = q.shape[1]
    dtype = v.dtype
    k, v = (jnp.where(valid[..., None, None], x.astype(jnp.float32), 0.) for x in (k, v))
    block = jax.checkpoint(_strip, static_argnums=(4, 7, 8))
    return jnp.concatenate([block(q, k, v, valid, mechanism, coefficients, theta, i, min(i + 128, time))
                            for i in range(0, time, 128)], axis=1).astype(dtype)


def attend(q, k, v, valid, mechanism, coefficients=None, theta=None, *, require_fused=False, precision="split"):
    """[B,T,H,D] attention. The two coefficient channels multiply powers (8, 1)."""
    if (q.dtype == k.dtype == v.dtype == jnp.bfloat16 and q.shape[-1] == 64
            and q.shape[1] % 64 == 0 and jax.default_backend() == "gpu"):
        _validate(q, k, v, valid, mechanism, coefficients, theta)
        from scaffolds.transformer.attention.backends import fused_bea

        return fused_bea.attention(q, k, v, valid, mechanism, coefficients, theta, precision)
    if require_fused or precision != "split":
        raise RuntimeError(f"Fused BEA required for {mechanism}, got {q.shape} {q.dtype} on {jax.default_backend()}")
    return attend_reference(q, k, v, valid, mechanism, coefficients, theta)


def check_fused(mechanism, *, precision="split"):
    """Gate a BF16 GPU pilot on masked forward and VJP agreement with FP32."""
    import numpy as np

    if jax.default_backend() != "gpu":
        raise RuntimeError("The BEA qualification check requires a GPU")
    from scaffolds.transformer.attention.backends import fused_bea

    shape = (2, 128, 2, 64)
    rng = np.random.default_rng(11)
    # Dyadic operands keep cutoff and tie decisions independent of dot order.
    q, k = [jnp.asarray(np.clip(np.rint(rng.standard_normal(shape) * 16), -48, 48) / divisor,
                        jnp.bfloat16) for divisor in (64, 16)]
    k = k.at[:, 93].set(k[:, 27])
    v, g = [jnp.asarray(rng.standard_normal(shape), jnp.bfloat16) for _ in range(2)]
    valid = jnp.zeros(shape[:2], bool).at[0, 11:].set(True).at[0, 45:58].set(False)
    a = (jnp.asarray(rng.standard_normal((*shape[:3], 2)), jnp.float32)
         if mechanism in TWO_BAND else None)
    theta = jnp.asarray([[.14, -.21], [.33, -.4]], jnp.float32) if mechanism.endswith("_geom") else None

    def evaluate(fn, operands, cotangent):
        def apply(q, k, v, a, theta):
            return fn(q, k, v, valid, mechanism, a, theta)
        out, vjp = jax.vjp(apply, *operands)
        return (out, *vjp(cotangent))

    inputs = q, k, v, a, theta

    def run(*args):
        return fused_bea.attention(*args, precision=precision)

    got = jax.jit(evaluate, static_argnums=0)(run, inputs, g)
    fp32 = jax.tree.map(lambda x: x.astype(jnp.float32), inputs)
    ref = jax.jit(evaluate, static_argnums=0)(attend_reference, fp32, g.astype(jnp.float32))
    checks = {}
    for label, actual, expected in zip(("out", "dq", "dk", "dv", "da", "dtheta"), got, ref, strict=True):
        if expected is None:
            continue
        tolerance = 0.004 if actual.dtype == jnp.bfloat16 else 2e-4
        x, y = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
        error = float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-7))
        peak = float(np.max(np.abs(x - y)) / max(np.max(np.abs(y)), 1e-7))
        if not (error <= tolerance and peak <= 4 * tolerance):
            raise RuntimeError(f"{mechanism} {label} fused mismatch (relative L2 {error}, peak {peak})")
        if label != "dtheta" and np.any(x[1] != 0):
            raise RuntimeError(f"{mechanism} {label} has a nonzero fully padded row")
        checks[label] = dict(relative_l2=error, relative_peak=peak, tolerance=tolerance)
    return dict(mechanism=mechanism, shape=list(shape), checks=checks)
