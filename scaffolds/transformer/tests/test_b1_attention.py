"""B1 causal strips, independent row calculations and gradient checks."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.transformer.attention import b1


def _operands(mode, learned=False):
    rng = np.random.default_rng(19)
    bands = 2 if mode == "full" else 1
    shapes = [(2, 7, 2, width) for width in (3, 3, 4)] + [(2, 7, 6), (2, 6, bands), (2, bands)]
    values = [jnp.asarray(rng.normal(size=shape), jnp.float32) for shape in shapes]
    if learned:
        values.append(jnp.array([[2.7], [5.9]], dtype=jnp.float32))
    return values


def _rows(mode, cutoff, q, k, v, x, kernel, bias, raw=None):
    """Scalar NumPy reference over only keys visible at each query, differentiable by finite differences."""
    output = np.empty_like(v)
    for b, t, h in np.ndindex(*v.shape[:3]):
        a = x[b, t] @ kernel[h] / math.sqrt(x.shape[-1]) + bias[h]
        scores = k[b, :t + 1, h] @ q[b, t, h] / math.sqrt(q.shape[-1])
        gap = max(scores) - scores
        if mode == "gated_softmax":
            exp = np.exp(-gap)
            w = np.logaddexp(0., a[0]) * exp / sum(exp)
        else:
            r = cutoff if raw is None else np.logaddexp(0., raw[h, 0]) + 1e-6
            u = np.maximum(r - gap, 0.) / r
            w = sum(c * u ** p / math.sqrt(sum(u ** (2 * p)) + 1e-6) for c, p in zip(a, (8, 1)))
        output[b, t, h] = w @ v[b, :t + 1, h]
    return output


@pytest.mark.parametrize("mode,cutoff,learned", [
    ("gated_softmax", None, False), ("degree8", 6., True), ("full", 6., True), ("full", 8., False),
])
def test_partial_strips_values_and_derivatives(mode, cutoff, learned):
    inputs = _operands(mode, learned)
    exact = [np.asarray(t, np.float64) for t in inputs]
    rng = np.random.default_rng(92)
    cotangent = rng.normal(size=inputs[2].shape)

    def loss(q, k, v, x, kernel, bias, raw=None):
        y = b1.attention(q, k, v, x, mode=mode, cutoff=cutoff, b1_kernel=kernel, b1_bias=bias,
                         b1_cutoff_bias=raw, strip_size=3)
        return jnp.sum(y * jnp.asarray(cotangent, jnp.float32)), y

    (_, y), grads = jax.jit(jax.value_and_grad(loss, argnums=tuple(range(len(inputs))), has_aux=True))(*inputs)
    np.testing.assert_allclose(y, _rows(mode, cutoff, *exact), rtol=4e-6, atol=2e-6)
    # One independent direction per operand, including the maximum and learned cutoff terms.
    for i, grad in enumerate(grads):
        direction = rng.normal(size=grad.shape)

        def shifted(step):
            args = exact.copy()
            args[i] = args[i] + step * direction
            return np.sum(cotangent * _rows(mode, cutoff, *args))

        eps = 1e-5
        expected = (shifted(eps) - shifted(-eps)) / (2 * eps)
        np.testing.assert_allclose(np.sum(direction * np.asarray(grad)), expected, rtol=2e-5, atol=2e-5)


def test_initial_single_band_matches_full_and_broad_projection_gets_gradient():
    q, k, v, x, kernel, bias, raw = _operands("full", True)
    zeros = jnp.zeros_like(kernel)
    bias = jnp.broadcast_to(jnp.array([1., 0.]), bias.shape)

    def call(w, mode):
        return b1.attention(q, k, v, x, mode=mode, cutoff=6., b1_kernel=w, b1_bias=bias[:, :w.shape[-1]],
                            b1_cutoff_bias=raw)

    np.testing.assert_array_equal(call(zeros, "full"), call(zeros[..., :1], "degree8"))
    grads = jax.grad(lambda w: call(w, "full").sum())(zeros)
    assert np.all(np.linalg.norm(grads, axis=1) > 0)


def test_tied_maximum_and_cutoff_boundary_with_signed_weights():
    # Last query sees a key exactly on the cutoff, a tie for largest, and one intermediate key.
    q = jnp.ones((1, 4, 1, 1))
    k = jnp.array([-6., 0., -2., 0.]).reshape(q.shape)
    v = jnp.array([1., 2., 3., 2.]).reshape(q.shape)

    def call(k):
        return b1.attention(q, k, v, q[..., 0], mode="full", cutoff=6., strip_size=3,
                            b1_kernel=jnp.zeros((1, 1, 2)), b1_bias=jnp.array([[1., -0.5]]),
                            return_diagnostics=True)

    _, stats = call(k)
    assert stats["kernel_min"] < 0
    np.testing.assert_allclose(stats["b1_active_fraction"], [7 / 10])
    np.testing.assert_allclose(stats["b1_singleton_fraction"], [2 / 4])
    dk = jax.grad(lambda keys: call(keys)[0][0, -1, 0, 0])(k).ravel()
    assert dk[0] == 0  # ReLU derivative at the cutoff
    assert dk[1] == dk[3] != 0
    np.testing.assert_allclose(dk.sum(), 0., atol=1e-6)  # row-shift invariance includes the moving maximum


@pytest.mark.parametrize("mode", b1.MODES)
def test_masking_diagnostics_and_nonfinite_score(mode):
    # Exercise the diagnostic scan's final partial block, as well as the strips.
    time = b1.QUERY_BLOCK_SIZE + 1
    q = jnp.ones((1, time, 1, 1))
    channels = 2 if mode == "full" else 1
    bias = [math.log(math.expm1(1.))] if mode == "gated_softmax" else [1., 0.][:channels]

    def call(k):
        return b1.attention(q, k, q, q[..., 0], mode=mode, cutoff=None if mode == "gated_softmax" else 6.,
                            b1_kernel=jnp.zeros((1, 1, channels)), b1_bias=jnp.array([bias]),
                            return_diagnostics=True)

    y, stats = call(q)
    assert y.dtype == jnp.float32
    assert stats["invalid_score_count"] == stats["invalid_output_count"] == 0
    assert stats["score_min"] == stats["score_max"] == 1.
    if mode == "gated_softmax":
        assert stats["normalizer_min"] == 1. and stats["normalizer_max"] == time
        np.testing.assert_allclose(y, 1., atol=1e-6)
    else:
        np.testing.assert_allclose(stats["b1_active_fraction"], [1.])
        np.testing.assert_allclose(stats["b1_singleton_fraction"], [1 / time])
        np.testing.assert_allclose(y.ravel(), np.sqrt(np.arange(1, time + 1)), atol=1e-5)
    np.testing.assert_allclose(stats["b1_output_rms"], [np.sqrt(np.mean(np.square(y)))], rtol=2e-6)
    poisoned, bad = call(q.at[0, -1, 0, 0].set(-jnp.inf))
    np.testing.assert_array_equal(y[:, :-1], poisoned[:, :-1])
    assert bad["invalid_score_count"] == bad["invalid_output_count"] == 1
    assert np.isnan(poisoned[0, -1, 0, 0])
