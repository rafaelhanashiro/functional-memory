import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.transformer.attention.nonnegative_polynomial import query_polynomial_from_readout
from scaffolds.transformer.configs import Config, ModelConfig
from scaffolds.transformer.training.polynomial_gradient_probe import first_token_measurements
from scaffolds.transformer.training.query_dynamics import make_probe, measure_batch
from scaffolds.transformer.training.state import create_state


@pytest.mark.parametrize("kind,initial", [
    ("direct", "squared_half_taylor"), ("single_square", "squared_half_taylor"),
    ("sum_of_two", "squared_half_taylor"), ("sum_of_squares", "squared_half_taylor"),
    ("sum_of_squares", "taylor"),
])
def test_full_batch_factor_gradients_and_first_tokens(kind, initial):
    # Nonzero amplitudes exercise the input-dependent path into the stored projections.
    cfg = Config()
    scale = "factorial" if kind == "direct" else "none"
    cfg.model = ModelConfig(vocab_size=32, max_seq_len=8, num_layers=1, hidden_size=16,
                            num_heads=2, num_kv_heads=2, qk_head_dim=4, value_head_dim=8, intermediate_size=32,
                            attention_degree=8, attention_coefficients="learned", attention_normalization=False,
                            attention_coefficient_sharing="per_head", attention_coefficient_conditioning="query",
                            attention_coefficient_parameterization=kind, attention_coefficient_initialization=initial,
                            attention_coefficient_scale=scale, attention_coefficient_amplitude_scale=scale,
                            attention_coefficient_amplitude_initial=.2, attention_coefficient_projection_initial_std=.25,
                            attention_coefficient_activation="tanh", attention_output_scaling="head_rms_norm",
                            attention_backend="blocked", initialization="transformer_reference")
    cfg.train.dtype = "float32"
    cfg.data.synthetic_vocab_size = 32
    cfg.data.sequence_length = 9
    rng = jax.random.key(190)
    state = create_state(cfg, rng)
    probe = make_probe(state.graphdef, cfg.model, first_token=True)
    tokens = jax.random.randint(rng, (2, 4, 9), 0, cfg.model.vocab_size)
    data = measure_batch(probe, state.params, tokens)
    for name in ("bias", "amplitude"):
        for approx in (name+"_signed", "reconstructed_"+name):
            np.testing.assert_allclose(data[approx], data["direct_"+name], atol=2e-6, rtol=.001)
        selected = "rows_"+name+"_"
        np.testing.assert_allclose(data[selected+"key_bias_gradient"].sum(-1), data[selected+"bias"], atol=2e-6)
    def first(name):
        return data["first_token_"+name]
    assert first("pre_output_rms").shape == (1, 8, 2)
    np.testing.assert_allclose(first("native_weight_projection"), first("weight"), atol=3e-6, rtol=3e-6)
    parts = first("component_values")
    expected = (np.sum(parts**2, axis=-1) if kind in ("single_square", "sum_of_squares")
                else np.sum(parts, axis=-1))
    np.testing.assert_allclose(expected, first("weight"), atol=3e-6, rtol=3e-6)
    np.testing.assert_allclose(first("bias_gradient_l2"), np.abs(first("weight_gradient"))
                               * first("weight_bias_jacobian_l2"), atol=1e-7, rtol=.005)
    assert np.all(first("reconstructed_z_error_rms") < 5e-6)
    assert np.any(first("kernel_gradient_l2") > 0)
    # The same sequences in two pieces are concatenated; gradient units include the complete batch size.
    half = measure_batch(probe, state.params, tokens[:1])
    np.testing.assert_allclose(first("bias_gradient_l2")[:, :4] * 2, half["first_token_bias_gradient_l2"],
                               rtol=.001, atol=1e-7)


@pytest.mark.parametrize("kind", ["direct", "single_square"])
def test_stored_parameter_jacobian_at_root_and_in_epsilon_floor(kind):
    from types import SimpleNamespace
    model = SimpleNamespace(attention_degree=4, attention_coefficient_parameterization=kind,
                            attention_coefficient_initialization="squared_half_taylor",
                            attention_score_prefactor="none", attention_score_transform="identity", rms_norm_eps=1e-6)
    generated = (jnp.zeros((2, 5)).at[1, 0].set(-.0002) if kind == "direct"
                 else -jnp.ones((2, 3)).at[1, 0].set(.97))
    expand = lambda x: query_polynomial_from_readout(x, 4, kind, "squared_half_taylor")
    scale = jnp.asarray([1/math.factorial(r) for r in range(5)]) if kind == "direct" else 1.
    v, gain = jnp.asarray([-.5, .25]), jnp.asarray([2., .75])
    # Score zero isolates the constant coefficient. Choose z=0 or nonzero z below the norm floor.
    def normalized(readout, delta):
        z = expand(readout + delta * scale)[0] * v
        return gain * z / jnp.sqrt(jnp.mean(z*z) + model.rms_norm_eps)
    expected = jax.vmap(lambda r: jax.jacrev(lambda d: normalized(r, d))(jnp.zeros_like(r)))(generated)
    reshape = lambda tensor: tensor[None, :, None, None, :]
    readout, c = reshape(generated), reshape(expand(generated))
    q, values = reshape(jnp.zeros((2, 1))), reshape(jnp.broadcast_to(v, (2, 2)))
    z = c[..., :1] * values
    capture = (q, q, values, z, c, gain[None, None], jnp.zeros((1,2,1,2)))
    data = first_token_measurements(capture, jnp.zeros_like(z), jnp.zeros_like(readout), readout,
                                    expand, scale, None, None, model)
    norm = jnp.sqrt(jnp.mean(jnp.sum(expected**2, axis=-1), axis=-1))
    np.testing.assert_allclose(data["first_token_bias_jacobian_rms"].ravel(), norm, rtol=1e-5)
    assert (norm[0] == 0) == (kind == "single_square")
    assert norm[1] > 0
