"""LM-style SoS attention in the Electricity forecaster."""
from dataclasses import replace
from itertools import product

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.electricity import prepare_horizon, sos
from scaffolds.transformer.attention.input_dependent import query_polynomial_attention
from scaffolds.transformer.attention.nonnegative_polynomial import query_square_coefficients, taylor_square_factors
from scaffolds.transformer.configs import config_to_dict
from scaffolds.transformer.models.architectures.continuous import create_continuous_state


def test_sos_grid_matches_electricity_controls():
    shapes = ((4, 128), (8, 256), (12, 384))
    expected = set(product((4, 8), ("poly_base", "poly_query", "poly_coeff"), ("direct", "residual"),
                           shapes, (1, 2, 4), (11, 23, 37, 53, 71)))
    names = set()
    for name, cfg in sos.grid():
        model, settings = cfg["model"], cfg["data"]["dataset_config"]
        degree, heads = model["attention_degree"], model["num_heads"]
        shape = (model["num_layers"], model["hidden_size"])
        variant, mode, seed = settings["horizon_variant"], settings["forecast_mode"], cfg["train"]["seed"]
        expected.remove((degree, variant, mode, shape, heads, seed))
        names.add(name)

        ref = prepare_horizon.recipe(variant, heads, mode, seed, shape=shape)
        ref.model = replace(ref.model, attention_degree=degree, attention_score_transform="softplus",
                            attention_score_prefactor="exp", attention_coefficient_parameterization="sum_of_squares",
                            attention_coefficient_scale="none", attention_coefficient_amplitude_scale="none")
        ref.train.wandb_run_name = name
        assert cfg == config_to_dict(ref)
    assert not expected and len(names) == 540


@pytest.mark.parametrize("degree", (4, 8))
def test_sos_weights_and_gradients(degree):
    """Compare the blocked kernel to directly squaring the two query polynomials."""
    cfg = sos.recipe(degree, "poly_base", 2, "direct", 11).model
    assert cfg.attention_coefficient_parameterization == "sum_of_squares"
    assert cfg.attention_coefficient_scale == cfg.attention_coefficient_amplitude_scale == "none"
    assert cfg.attention_coefficient_initialization == "taylor"
    assert cfg.attention_coefficient_input_power == 0 and not cfg.attention_normalization
    assert cfg.attention_output_scaling == "head_rms_norm" and cfg.attention_head_rms_prescale == "max_abs"

    def actual(q, k, v, g):
        coeff = query_square_coefficients(g, degree)
        return query_polynomial_attention(q, k, v, coeff, backend=cfg.attention_backend,
                                          blocked_implementation=cfg.attention_blocked_implementation,
                                          score_transform=cfg.attention_score_transform,
                                          score_prefactor=cfg.attention_score_prefactor)

    def reference(q, k, v, g):
        s = jnp.einsum("bihd,bjhd->bhij", q, k) / q.shape[-1]**0.5
        z = jax.nn.softplus(s)
        factors = jnp.asarray(taylor_square_factors(degree)) * (1 + g) / 2
        factors = factors.transpose(0, 2, 1, 3)

        def square(coeff):
            return sum(coeff[..., r, None] * z**r for r in range(coeff.shape[-1]))**2

        split = degree // 2 + 1
        weights = jnp.exp(s) * (square(factors[..., :split]) + square(factors[..., split:]))
        return jnp.einsum("bhij,bjhd->bihd", jnp.tril(weights), v)

    rng = np.random.default_rng(13)
    shape = (1, 7, 2, cfg.qk_head_dim)
    q, k, v, dy = (jnp.asarray(rng.normal(size=shape), jnp.float32) for _ in range(4))
    g = jnp.asarray(rng.normal(size=(*shape[:-1], degree + 1)), jnp.float32)
    pred, backward = jax.vjp(actual, q, k, v, g)
    target, expected = jax.vjp(reference, q, k, v, g)
    np.testing.assert_allclose(pred, target, atol=2e-5, rtol=2e-5)
    for grad, ref in zip(backward(dy), expected(dy), strict=True):
        np.testing.assert_allclose(grad, ref, atol=5e-5, rtol=5e-5)


def test_forecast_day_reaches_only_the_requested_sos_factors():
    def model(variant):
        cfg = sos.recipe(8, variant, 2, "residual", 11)
        cfg.model = replace(cfg.model, num_layers=1)
        state = create_continuous_state(cfg, input_dim=9, output_dim=96)
        return nnx.merge(state.graphdef, state.params)

    x = jnp.asarray(np.random.default_rng(7).normal(size=(2, 5, 9)), jnp.float32)
    base, query, both = (model(variant) for variant in ("poly_base", "poly_query", "poly_coeff"))
    # The day-specific query affects the forecast even while all factors start at their Taylor values.
    np.testing.assert_allclose(both(x), query(x), atol=2e-6)
    assert jnp.max(jnp.abs(query(x) - base(x))) > 1e-5

    for network in (base, query, both):
        amplitude = network.query_polynomial_amplitude
        amplitude[...] = jnp.full_like(amplitude[...], .6)
        # Make coordinate zero invisible to Q. Only the factor generator can now see a day offset there.
        kernel = network.layers_0.attention.q_proj.kernel
        kernel[...] = kernel[...].at[0].set(0.)
    for network in (query, both):
        day = network.day_embedding
        day[...] = jnp.zeros_like(day[...]).at[1, 0].set(1.)
    baseline = base(x)
    np.testing.assert_allclose(query(x), baseline, atol=2e-6)
    pred = both(x)
    diff = pred - baseline
    np.testing.assert_allclose(diff[..., :24], 0., atol=2e-6)
    np.testing.assert_allclose(diff[..., 48:], 0., atol=2e-6)
    assert jnp.max(jnp.abs(diff[..., 24:48])) > 1e-5
    np.testing.assert_allclose(pred[:, 2], both(x[:, :3], last_only=True), atol=2e-5)
