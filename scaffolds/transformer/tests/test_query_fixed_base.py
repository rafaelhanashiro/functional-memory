"""Compare the full fixed-base weights and every gradient with independent dense formulas."""
import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.transformer.attention.input_dependent import query_polynomial_attention
from scaffolds.transformer.tests.test_mosaic_query import _assert_all, _inputs, _vjp


def dense(q, k, v, c, base):
    s = jnp.einsum("bthd,bihd->bhti", q, k, preferred_element_type=jnp.float32) / math.sqrt(q.shape[-1])
    weights = (jnp.exp(s) if base == "exp" else
               sum(s**r / math.factorial(r) for r in range(c.shape[-1])))
    for r in range(c.shape[-1]):
        weights = weights + c[..., r].transpose(0, 2, 1)[..., None] * s**r
    weights = jnp.tril(weights)
    return jnp.einsum("bhti,bihd->bthd", weights, v, preferred_element_type=jnp.float32).astype(v.dtype)


@pytest.mark.parametrize("base", ("taylor", "exp"))
def test_reference_starts_at_base_and_trains_residual(base):
    operands, cotangent = _inputs(8, 64, time=8, heads=1)
    q, k, v, c = [x.astype(jnp.float32) for x in operands]
    c = jnp.zeros_like(c)
    actual = partial(query_polynomial_attention, query_fixed_base=base, backend="blocked")
    expected = partial(dense, base=base)
    a, ga = _vjp(actual, (q, k, v, c), cotangent.astype(jnp.float32))
    b, gb = _vjp(expected, (q, k, v, c), cotangent.astype(jnp.float32))
    for x, y in zip((a, *ga), (b, *gb), strict=True):
        np.testing.assert_allclose(x, y, rtol=2e-4, atol=2e-4)
    assert np.max(np.abs(ga[-1][..., 1:])) > 0


@pytest.mark.gpu
@pytest.mark.parametrize("base", ("taylor", "exp"))
def test_mosaic_residual_forward_and_vjp(base):
    if jax.default_backend() != "gpu":
        pytest.skip("requires a Mosaic GPU")
    operands, cotangent = _inputs(8, 64, time=512)
    q, k, v, c = operands
    signed = -0.35 * c.at[..., 0].set(0)
    operands = (q, k, v, signed)
    actual = partial(query_polynomial_attention, query_fixed_base=base, backend="mosaic")
    expected = partial(dense, base=base)
    got = jax.jit(partial(_vjp, actual))(operands, cotangent)
    reference_operands = tuple(x.astype(jnp.float32) for x in operands)
    with jax.default_matmul_precision("highest"):
        want = jax.jit(partial(_vjp, expected))(reference_operands, cotangent.astype(jnp.float32))
    _assert_all(got, want, base)
