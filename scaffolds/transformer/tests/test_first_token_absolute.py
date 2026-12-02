"""First-token absolute polynomial on the blocked training and diagnostic routes."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.transformer.attention.core import attention_core


@pytest.mark.parametrize("conditioning", ["static", "query"])
@pytest.mark.parametrize("implementation", ["scan", "strips"])
def test_first_token_absolute_against_dense(conditioning, implementation):
    # The three heads have a negative, positive and zero weight at (0,0).
    # The first head also has a zero v0, but its dV must use |p0|.
    rng = np.random.default_rng(13)
    q, k, v = (jnp.asarray(rng.normal(size=(1, 5, 3, 4)), jnp.float32) for _ in range(3))
    q = q.at[:, 0].set(1)
    k = k.at[:, 0].set(jnp.asarray([[-.5], [.5], [0]]))
    v = v.at[:, 0, 0].set(0)
    coeff = jnp.tile(jnp.asarray([0., 1., .25]), (3, 1))
    if conditioning == "query":
        coeff = jnp.broadcast_to(coeff, (*q.shape[:3], 3)).at[:, 1:].add(.125)
    key = "polynomial_coefficients" if conditioning == "static" else "query_polynomial_coefficients"

    def run(q, k, v, c, diagnostics=False):
        return attention_core(q, k, v, attention_degree=2, attention_normalization=False,
                              first_token_absolute=True, return_first_token_slope=diagnostics,
                              blocked_implementation=implementation, return_diagnostics=diagnostics, **{key: c})

    def dense(q, k, v, c):
        scores = jnp.einsum("bthd,bkhd->bthk", q, k) / math.sqrt(q.shape[-1])
        c = jnp.broadcast_to(c, (*q.shape[:3], 3))
        weights = (c[..., 2, None] * scores + c[..., 1, None]) * scores + c[..., 0, None]
        p0 = weights[:, 0, :, 0]
        weights = weights.at[:, 0, :, 0].set(jax.lax.stop_gradient(jnp.sign(p0)) * p0)
        weights = jnp.where(jnp.arange(q.shape[1])[:, None, None] >= jnp.arange(k.shape[1]), weights, 0)
        return jnp.einsum("bthk,bkhd->bthd", weights, v), jnp.sum(weights < 0)

    inputs = (q, k, v, coeff)
    actual, actual_vjp = jax.vjp(run, *inputs)
    expected, expected_vjp = jax.vjp(lambda *args: dense(*args)[0], *inputs)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
    cotangent = jnp.asarray(rng.normal(size=v.shape), jnp.float32)
    for actual_grad, expected_grad in zip(actual_vjp(cotangent), expected_vjp(cotangent)):
        np.testing.assert_allclose(actual_grad, expected_grad, rtol=3e-5, atol=3e-5)
    (observed, diagnostics), slope = run(*inputs, diagnostics=True)
    np.testing.assert_array_equal(slope, [[-1., 1., 0.]])
    np.testing.assert_allclose(observed, expected, rtol=2e-5, atol=2e-5)
    assert int(diagnostics["negative_weight_count"]) == int(dense(*inputs)[1])


def test_query_validation_preserves_projected_coefficients_and_counts_absolute_weights():
    from dataclasses import replace

    from scaffolds.transformer.configs import Config, ModelConfig
    from scaffolds.transformer.training.diagnostics import attention_diagnostics, fixed_diagnostic_sample
    from scaffolds.transformer.training.state import create_state

    config = Config()
    config.model = ModelConfig(
        vocab_size=32, max_seq_len=8, hidden_size=16, intermediate_size=32, num_layers=1,
        num_heads=2, num_kv_heads=2, qk_head_dim=4, value_head_dim=8, attention_backend="blocked",
        attention_degree=8, attention_normalization=False, attention_coefficients="learned",
        attention_coefficient_conditioning="query", attention_coefficient_activation="tanh",
        attention_coefficient_scale="factorial", attention_coefficient_sharing="per_head",
        attention_coefficient_amplitude_scale="factorial", attention_coefficient_projection_initial_std=.25,
        attention_coefficient_amplitude_initial=0, attention_output_scaling="head_rms_norm",
        initialization="transformer_reference")
    config.train.dtype = "float32"
    config.data = replace(config.data, synthetic_vocab_size=32, sequence_length=9)
    sample, provenance = fixed_diagnostic_sample(config)

    def validation(absolute):
        recipe = replace(config, model=replace(config.model, attention_first_token_absolute=absolute))
        state = create_state(recipe, jax.random.key(42))
        # Set only b0 and a0. The actual coefficients vary by query, and every weight is negative.
        for name, value in (("query_polynomial_bias", -2.), ("query_polynomial_amplitude", .25)):
            parameter = state.params[name]
            parameter[...] = jnp.zeros_like(parameter[...]).at[..., 0].set(value)
        report = attention_diagnostics(state, recipe, sample, provenance)
        assert report["valid"], report["issues"]
        return report

    signed, absolute = validation(False), validation(True)
    expected = signed["coefficients"]["effective_summary"]
    actual = absolute["coefficients"]["effective_summary"]
    assert set(actual) == set(expected) == {"mean", "std", "min", "max"}
    assert np.all(np.asarray(expected["std"])[..., 0] > 0)
    assert np.all(np.asarray(expected["max"])[..., 0] < 0)
    for name in expected:
        np.testing.assert_allclose(actual[name], expected[name], rtol=1e-6, atol=1e-6)
    signed_layer, absolute_layer = signed["layers"][0], absolute["layers"][0]
    assert signed_layer["negative_weight_count"] == signed_layer["causal_entry_count"]
    assert absolute_layer["negative_weight_count"] == signed_layer["negative_weight_count"] - config.model.num_heads
