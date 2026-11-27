"""Check native gradients and their per-key decomposition for exp(s) [U(z)^2 + V(z)^2]."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.transformer.attention.nonnegative_polynomial import taylor_square_factors
from scaffolds.transformer.configs import Config, ModelConfig
from scaffolds.transformer.training.loop import accumulated_train_step
from scaffolds.transformer.training.query_dynamics import make_probe, measure_batch
from scaffolds.transformer.training.state import create_state


@pytest.fixture(scope="module")
def measured_sos():
    model = ModelConfig(
        vocab_size=32, max_seq_len=8, num_layers=2, hidden_size=16, num_heads=2,
        num_kv_heads=2, qk_head_dim=8, value_head_dim=8, intermediate_size=32,
        attention_degree=8, attention_backend="blocked", attention_normalization=False,
        attention_coefficients="learned", attention_coefficient_sharing="per_head",
        attention_coefficient_conditioning="query", attention_coefficient_activation="tanh",
        attention_coefficient_parameterization="sum_of_squares",
        attention_coefficient_amplitude_initial=0., attention_coefficient_projection_initial_std=.25,
        attention_score_prefactor="exp", attention_score_transform="softplus",
        attention_output_scaling="head_rms_norm", attention_head_rms_prescale="max_abs",
        qk_norm=True, qk_norm_type="rms_norm", qk_norm_sharing="per_layer",
        qk_norm_head_scale=True, initialization="transformer_truncated_reference",
    )
    config = Config(model=model)
    config.data.synthetic_vocab_size = model.vocab_size
    config.data.sequence_length = model.max_seq_len + 1
    config.train.dtype = "float32"
    config.optim.warmup_steps = 0
    key = jax.random.key(7)
    state = create_state(config, key)
    # Distinct nonzero amplitudes and asymmetrical factors exercise all three parameter paths.
    random = np.random.default_rng(19)
    for name, center in (("query_polynomial_bias", .6), ("query_polynomial_amplitude", .25)):
        parameter = state.params[name]
        parameter[...] = jnp.asarray(random.normal(center, .35, size=parameter.shape), dtype=jnp.float32)
    batches = jax.random.randint(key, (2, 4, 9), 0, model.vocab_size)
    updated, loss, coordinates = accumulated_train_step(
        state, batches, jax.random.split(key, len(batches)), query_gradient_dynamics=True,
    )
    measured = measure_batch(make_probe(state.graphdef, model), state.params, batches)
    return model, state, updated, loss, np.asarray(coordinates), measured


def test_sos_probe_matches_actual_optimizer_step(measured_sos):
    model, state, updated, loss, coordinates, measured = measured_sos
    assert coordinates.shape == (6, model.num_layers, model.num_heads, model.attention_degree + 1)
    np.testing.assert_allclose(measured["nll"], loss, rtol=2e-6)
    for role, offset in (("bias", 0), ("amplitude", 2)):
        assert np.linalg.norm(coordinates[offset]) > 0.
        for name in (role + "_signed", "direct_" + role, "reconstructed_" + role):
            np.testing.assert_allclose(measured[name], coordinates[offset], atol=3e-6, rtol=1e-3)
        assert np.all(np.abs(measured[role + "_signed"]) <= measured[role + "_abs"] + 1e-6)
        param = "query_polynomial_" + role
        np.testing.assert_array_equal(coordinates[offset + 1], updated.params[param][...] - state.params[param][...])
    assert np.linalg.norm(coordinates[4]) > 0.
    np.testing.assert_allclose(measured["kernel_signed_l2"], coordinates[4], atol=3e-6, rtol=1e-3)
    kernel_delta = updated.params["query_polynomial_kernel"][...] - state.params["query_polynomial_kernel"][...]
    np.testing.assert_allclose(coordinates[5], np.linalg.norm(kernel_delta, axis=-2), rtol=1e-6)


@pytest.mark.parametrize("role", ("bias", "amplitude"))
def test_sos_selected_keys_follow_factor_derivative(measured_sos, role):
    model, state, _, _, _, measured = measured_sos
    rows = {k.removeprefix(f"rows_{role}_"): v for k, v in measured.items() if k.startswith(f"rows_{role}_")}
    degree = model.attention_degree
    split = degree // 2 + 1
    coordinate = rows["coordinate"]
    family = coordinate >= split
    order = np.where(family, coordinate - split, coordinate)
    assert set(coordinate.ravel()) == set(range(degree + 1))
    np.testing.assert_array_equal(rows["factor_family"], family)
    np.testing.assert_array_equal(rows["order"], order)
    # Recompute the factors from the captured activation and actual model parameters in FP64.
    index = (rows["layer"], rows["head"])
    weights = np.asarray(state.params["query_polynomial_kernel"][...], dtype=float)[index]
    bias = np.asarray(state.params["query_polynomial_bias"][...], dtype=float)[index]
    amplitude = np.asarray(state.params["query_polynomial_amplitude"][...], dtype=float)[index]
    gates = np.tanh(np.einsum("...d,...dj->...j", rows["x"], weights))
    taylor = np.asarray(taylor_square_factors(degree))
    factors = .5 * taylor * (1 + bias + amplitude * gates)
    np.testing.assert_allclose(rows["factor_coefficients"], factors, atol=2e-6, rtol=2e-5)
    # For a stored offset in U_j, dw/db = exp(s) f_j U(z) z^j; likewise for V_j.
    score = rows["score"].astype(float)
    valid = np.arange(score.shape[-1]) <= rows["position"][..., None]
    z = np.logaddexp(0., score)
    powers = z[..., None] ** np.arange(split)
    u = np.einsum("...j,...kj->...k", factors[..., :split], powers)
    v = np.einsum("...j,...kj->...k", factors[..., split:], powers[..., :-1])
    exp_score = np.where(valid, np.exp(score), 0.)
    np.testing.assert_allclose(rows["attention_weight"], exp_score * (u*u + v*v), rtol=3e-4, atol=2e-6)
    derivative = exp_score * taylor[coordinate, None] * np.where(family[..., None], v, u) * z**order[..., None]
    per_key = rows["h_dot_v"] * derivative
    np.testing.assert_allclose(rows["key_bias_gradient"], per_key, atol=2e-6, rtol=2e-4)
    np.testing.assert_allclose(per_key.sum(-1), rows["bias"], atol=3e-6, rtol=3e-4)
    gate = np.take_along_axis(gates, coordinate[..., None], axis=-1)[..., 0]
    projected_amplitude = np.take_along_axis(amplitude, coordinate[..., None], axis=-1)[..., 0]
    np.testing.assert_allclose(rows["gate"], gate, atol=1e-6)
    np.testing.assert_allclose(rows["kernel_multiplier"], per_key.sum(-1) * projected_amplitude * (1 - gate**2),
                               atol=3e-6, rtol=3e-4)
    expected = per_key.sum(-1) if role == "bias" else per_key.sum(-1) * gate
    np.testing.assert_allclose(rows["criterion"], expected, atol=3e-6, rtol=3e-4)
    np.testing.assert_allclose(rows["reconstructed_z"], rows["z"], rtol=3e-4, atol=2e-6)
