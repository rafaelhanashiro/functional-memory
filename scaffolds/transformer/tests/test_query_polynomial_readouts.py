"""The raw query-polynomial ablations share one initial function in model coordinates."""
import math

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.transformer.attention.nonnegative_polynomial import (
    half_taylor_factor, query_polynomial_from_readout, query_square_reference,
)
from scaffolds.transformer.models import build_model
from scaffolds.transformer.tests.test_softplus_sos import _config
from scaffolds.transformer.training.diagnostics import attention_identity


def test_matched_query_polynomials_share_initial_kernel_and_backbone():
    q = [1 / (2**r * math.factorial(r)) for r in range(5)]
    expected = np.convolve(q, q)
    tokens = jnp.arange(8, dtype=jnp.int32)[None, :]
    reference = None
    for form, width in (("direct", 9), ("single_square", 5), ("sum_of_two", 18), ("sum_of_squares", 9)):
        scale = "factorial" if form == "direct" else "none"
        config = _config(attention_score_transform="identity", attention_coefficient_initialization="squared_half_taylor",
                         attention_coefficient_parameterization=form, attention_coefficient_scale=scale,
                         attention_coefficient_amplitude_scale=scale)
        model = build_model(config.model, 42)
        logits, coefficients = model(tokens, return_coefficients=True)
        np.testing.assert_allclose(coefficients, np.broadcast_to(expected, coefficients.shape), rtol=1e-6)
        state = {p: np.asarray(v[...]) for p, v in nnx.to_flat_state(nnx.state(model, nnx.Param))}
        backbone = {p: v for p, v in state.items() if not p[0].startswith("query_polynomial_")}
        weights = state[("query_polynomial_kernel",)]
        assert weights.shape[-1] == width
        if form == "sum_of_two":
            assert not np.array_equal(weights[..., :9], weights[..., 9:])
        if reference is None:
            reference = backbone, logits
        for path in backbone:
            np.testing.assert_array_equal(backbone[path], reference[0][path])
        np.testing.assert_allclose(logits, reference[1], rtol=3e-4, atol=2e-5)
        identity = attention_identity(config)
        assert identity["attention_coefficient_generator_count"] == width
        assert identity["attention_coefficient_count"] == width * 18 * 4


@pytest.mark.parametrize("form,width", (("single_square", 5), ("sum_of_two", 18), ("sum_of_squares", 9)))
def test_readout_value_and_gradient_match_independent_branch_evaluation(form, width):
    g = jax.random.normal(jax.random.key(14), (width,))
    s = jnp.array(-1.7)

    def expanded(g, s):
        coeff = query_polynomial_from_readout(g, 8, form, "squared_half_taylor")
        return jnp.polyval(coeff[::-1], s)

    def independent(g, s):
        if form == "sum_of_two":
            scale = jnp.array([1 / (2 * math.factorial(r)) for r in range(9)])
            return jnp.polyval((g[:9] * scale)[::-1], s) + jnp.polyval((g[9:] * scale)[::-1], s)
        if form == "single_square":
            coeff = jnp.array(half_taylor_factor(8)) * (1 + g) / 2
            return jnp.polyval(coeff[::-1], s) ** 2
        coeff = jnp.array(query_square_reference(8, "squared_half_taylor")) * (1 + g) / 2
        return jnp.polyval(coeff[:5][::-1], s) ** 2 + jnp.polyval(coeff[5:][::-1], s) ** 2

    value, grads = jax.value_and_grad(expanded, argnums=(0, 1))(g, s)
    target, ref_grads = jax.value_and_grad(independent, argnums=(0, 1))(g, s)
    for a, b in zip((value, *grads), (target, *ref_grads)):
        np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-5)
