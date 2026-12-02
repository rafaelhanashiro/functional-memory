"""The static and query Mosaic training paths apply |p| to the sole first-position weight."""
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.transformer.attention.core import attention_core


pytestmark = pytest.mark.gpu


def _vjp(fn, operands, cotangent):
    output, backward = jax.vjp(fn, *operands)
    return output, backward(cotangent)


@pytest.mark.parametrize("conditioning", ["static", "query"])
def test_native_absolute_first_weight_forward_and_backward(conditioning):
    if jax.default_backend() != "gpu" or jax.devices()[0].compute_capability not in ("9.0", "10.0", "10.3"):
        pytest.skip("Requires a supported Mosaic GPU")

    rng = np.random.default_rng(17)
    shape = (1, 2048, 4, 64)
    q, k, v = (jnp.asarray(rng.normal(0., .5, shape), dtype=jnp.bfloat16) for _ in range(3))
    # Exact first scores across four heads. The last value is zero, so output alone cannot
    # recover its negative weight. The third head exercises the chosen zero subgradient.
    scores = np.array([-1., 1., 0., -1.])
    channels = np.tile([.5, -.25], shape[-1] // 2)
    first_queries = jnp.asarray(scores * math.sqrt(shape[-1]), dtype=q.dtype)
    q = q.at[:, :2].set(0).at[0, :2, :, 0].set(first_queries)
    k = k.at[:, :2].set(0).at[0, 0, :, 0].set(1)
    v = v.at[0, 0].set(jnp.asarray(np.broadcast_to(channels, (4, 64)), dtype=v.dtype)).at[0, 0, 3].set(0)
    static = jnp.zeros((4, 9), jnp.float32).at[:, 1].set(1).at[:, 8].set(1/16)
    coeff = static
    field = "polynomial_coefficients"
    if conditioning == "query":
        field = "query_polynomial_coefficients"
        coeff = jnp.broadcast_to(static, (*shape[:3], 9)).at[:, 2:, :, 1].set(.5)

    def attend(first_token_absolute, q, k, v, c):
        return attention_core(q, k, v, backend="mosaic", attention_degree=8, attention_normalization=False,
                              first_token_absolute=first_token_absolute,
                              attention_coefficient_activation="tanh" if conditioning == "query" else "identity",
                              **{field: c})

    signed = jax.jit(partial(_vjp, partial(attend, False)))
    absolute = jax.jit(partial(_vjp, partial(attend, True)))
    operands = (q, k, v, coeff)
    weights = scores + scores**8/16
    signs = np.sign(weights)
    upstream = jnp.asarray(rng.normal(0., .5, shape), jnp.bfloat16)
    endpoint_signs = jnp.asarray(signs[None, :, None], dtype=upstream.dtype)
    signed_output, reference = signed(operands, upstream.at[:, 0].multiply(endpoint_signs))
    output, grads = absolute(operands, upstream)
    np.testing.assert_array_equal(output[0, 0], np.abs(weights[:, None]) * np.asarray(v[0, 0], float))
    # At the next position k0 still contributes its signed weight; k1 has zero score and weight.
    np.testing.assert_array_equal(output[0, 1], weights[:, None] * np.asarray(v[0, 0], float))
    np.testing.assert_array_equal(output[:, 1:], signed_output[:, 1:])
    for name, got, want in zip(("q", "k", "v", "coefficients"), grads, reference, strict=True):
        np.testing.assert_allclose(np.asarray(got, float), np.asarray(want, float),
                                   rtol=1e-4, atol=1e-5, err_msg=f"full-context d{name}")

    # Independently differentiate |s+s^8/16|v for a cotangent supported only on row 0;
    # this checks every coefficient order, and dV even when v0=0.
    _, (dq, dk, dv, dc) = absolute(operands, jnp.zeros_like(v).at[:, 0].set(1))
    dw = np.asarray(v[0, 0], float).sum(axis=-1) * signs
    ds = dw * (1 + scores**7/2)
    np.testing.assert_array_equal(dq[0, 0], ds[:, None] * np.asarray(k[0, 0], float) / math.sqrt(shape[-1]))
    np.testing.assert_array_equal(dk[0, 0], ds[:, None] * np.asarray(q[0, 0], float) / math.sqrt(shape[-1]))
    np.testing.assert_array_equal(dv[0, 0], np.broadcast_to(np.abs(weights[:, None]), (4, 64)))
    np.testing.assert_array_equal(dc if conditioning == "static" else dc[0, 0],
                                  dw[:, None] * scores[:, None] ** np.arange(9))
