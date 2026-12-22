"""B1 at production context and precision versus independent dense FP64 on the CPU.

GPU acceptance runs every variant on the granted GPU before training. Two heads
exercise different score spreads, a signed learned mixture and individual cutoffs.
Inputs to the projection and Q/K/V and the output cotangent are rounded to BF16.
The kernel output and the new parameters and their gradients stay in FP32.
"""
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.transformer.attention import b1


def _dense(mode, cutoff, q, k, v, x, kernel, bias, *cutoff_bias):
    """Evaluate all causal pairs together. Only finite gaps enter the learned cutoff division."""
    scores = jnp.einsum("bthd,bjhd->bthj", q, k) / math.sqrt(q.shape[-1])
    a = jnp.einsum("btd,hdm->bthm", x, kernel) / math.sqrt(x.shape[-1]) + bias
    causal = jnp.arange(q.shape[1])[None, :, None, None] >= jnp.arange(k.shape[1])
    masked = jnp.where(causal, scores, -jnp.inf)
    if mode == "gated_softmax":
        w = jax.nn.softmax(masked, axis=-1) * jnp.logaddexp(0., a)
    else:
        radius = jnp.logaddexp(0., cutoff_bias[0]) + 1e-6 if cutoff_bias else cutoff
        gaps = masked.max(axis=-1, keepdims=True) - scores
        u = jnp.where(causal & (gaps < radius), (radius - gaps) / radius, 0.)
        w = sum(a[..., m:m+1] * u**p / jnp.sqrt((u**(2*p)).sum(axis=-1, keepdims=True) + 1e-6)
                for m, p in enumerate((8, 1) if mode == "full" else (8,)))
    return jnp.einsum("bthj,bjhv->bthv", w, v)


def _vjp(function, inputs, tangent):
    out, pullback = jax.vjp(function, *inputs)
    return out, *pullback(tangent)


def _check(mode, cutoff, learned, *, time=2048):
    rng = np.random.default_rng(123)
    width, heads, hidden = 64, 2, 896
    channels = 2 if mode == "full" else 1
    # H100 XLA fails layout normalization for the singleton batch, two-head
    # backward at T=2048. Exercise nontrivial batch and head axes together.
    shape = (2, time, heads, width)
    # Exact dyadic scores prevent rounding-dependent ties at the maximum or cutoff.
    q, k = (np.rint(32 * rng.standard_normal(shape)).clip(-96, 96) / 32 for _ in range(2))
    q[:, :, 1] *= 2
    operands = [jnp.asarray(t, jnp.bfloat16) for t in
                (q, k, rng.standard_normal(shape), rng.standard_normal((shape[0], time, hidden)))]
    operands += [jnp.asarray(rng.standard_normal((heads, hidden, channels)), jnp.float32),
                 jnp.asarray(rng.standard_normal((heads, channels)), jnp.float32)]
    if learned:
        operands.append(jnp.asarray([[4.25], [7.625]], jnp.float32))
    cotangent = jnp.asarray(rng.standard_normal(shape), jnp.bfloat16).astype(jnp.float32)

    def production(q, k, v, x, kernel, bias, *cutoff_bias):
        return b1.attention(q, k, v, x, mode=mode, cutoff=cutoff, b1_kernel=kernel, b1_bias=bias,
                            b1_cutoff_bias=cutoff_bias[0] if learned else None)

    actual = jax.jit(partial(_vjp, production))(operands, cotangent)
    assert actual[0].dtype == jnp.float32
    cpu = jax.devices("cpu")[0]
    with jax.enable_x64(), jax.default_device(cpu):
        exact = [jax.device_put(np.asarray(t, np.float64), cpu) for t in operands]
        reference = jax.jit(partial(_vjp, partial(_dense, mode, cutoff)))(
            exact, jax.device_put(np.asarray(cotangent, np.float64), cpu))
    names = ["output", "dq", "dk", "dv", "dx", "dkernel", "dbias"] + (["dcutoff"] if learned else [])
    for name, got, want in zip(names, actual, reference, strict=True):
        low_precision = name in {"dq", "dk", "dv", "dx"}
        assert got.dtype == (jnp.bfloat16 if low_precision else jnp.float32)
        got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
        assert got.shape == want.shape and np.isfinite(got).all(), name
        # Compare each channel separately so an error in the broad branch cannot
        # hide behind the sharp one. BF16 input adjoints end with a BF16 cast.
        axis = tuple(range(got.ndim - 1)) if name in {"dkernel", "dbias"} else None
        error = np.sqrt(np.sum((got - want) ** 2, axis=axis) / np.sum(want ** 2, axis=axis))
        assert np.all(error < (0.0022 if low_precision else 1e-4)), (name, error)
        if low_precision:
            assert np.max(np.abs(got - want)) < 2 * 2**-8 * np.max(np.abs(want)), name


@pytest.mark.gpu
@pytest.mark.parametrize("mode, cutoff, learned", [
    ("gated_softmax", None, False), ("degree8", 6., True), ("full", 6., True),
    ("full", 6., False), ("full", 8., False),
])
def test_b1_production_length_forward_and_all_gradients(mode, cutoff, learned):
    if jax.default_backend() != "gpu":
        pytest.skip("Requires a GPU allocation")
    _check(mode, cutoff, learned)
