"""GPU qualification for signed cosine monomials with one sigmoid coefficient per power."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.transformer.attention.backends.fused_query_polynomial import fused_query_polynomial_attention
from scaffolds.transformer.attention.backends.mosaic.api import default_precision, query_polynomial_attention
from scaffolds.transformer.attention.input_dependent import normalize_coefficient_input, project_coefficients
from scaffolds.transformer.attention.qk_norm import unit_cosine_score_operands
from scaffolds.transformer.tests.test_mosaic_query import _assert_all, _inputs, _numpy_fp64, _vjp


@pytest.mark.gpu
@pytest.mark.parametrize(("backend", "degree"), [("mosaic", 8), ("fused", 16)], ids=("mosaic-m8", "fused-m16"))
def test_cosine_all_power_kernel(backend, degree):
    assert jax.default_backend() == "gpu"
    (q, k, v, _), cotangent = _inputs(degree, width=4, time=256)
    # The first query is orthogonal to its only causal key. The second sees one antiparallel
    # and one orthogonal key, so its output detects a lost sign on an odd power.
    axis = jnp.array([1, 0, 0, 0], dtype=q.dtype)
    perpendicular = jnp.array([0, 1, 0, 0], dtype=q.dtype)
    q = q.at[:, 0].set(perpendicular).at[:, 1].set(-axis)
    k = k.at[:, 0].set(axis).at[:, 1].set(perpendicular)
    q, k = unit_cosine_score_operands(q, k, eps=1e-6)

    orders = tuple(range(1, degree + 1))
    rng = np.random.default_rng(43)
    x = rng.standard_normal((*q.shape[:2], 32), dtype=np.float32)
    kernel = 0.2 * rng.standard_normal((q.shape[2], 32, degree), dtype=np.float32)
    # Make the signed response appreciable while keeping every gate trainable.
    offsets = np.where(np.arange(1, degree + 1) % 2, 0.75, -0.45).astype(np.float32)
    bias = np.broadcast_to(offsets, (q.shape[2], degree))
    c = project_coefficients(normalize_coefficient_input(jnp.asarray(x), "l2"), jnp.asarray(kernel), None,
                             activation="sigmoid", sigmoid_logit_bias=jnp.asarray(bias), orders=orders)
    x64 = x.astype(np.float64)
    unit = x64 / np.linalg.norm(x64, axis=-1, keepdims=True)
    logits = np.einsum("btd,hdr->bthr", unit, kernel) + bias
    expected_c = np.zeros((*q.shape[:3], degree + 1), dtype=np.float64)
    expected_c[..., 1:] = 1 / (1 + np.exp(-logits))
    np.testing.assert_array_equal(np.asarray(c[..., 0]), 0)
    np.testing.assert_allclose(np.asarray(c), expected_c, rtol=1e-6)

    if backend == "mosaic":
        attend = partial(query_polynomial_attention, precision=default_precision("query", degree))
    else:
        attend = fused_query_polynomial_attention
    actual = jax.jit(partial(_vjp, attend))((q, k, v, c), cotangent)
    expected = _numpy_fp64((q, k, v, expected_c), cotangent)
    _assert_all(actual, expected, f"{backend} cosine m={degree}")
    np.testing.assert_array_equal(np.asarray(actual[0][:, 0]), 0)
