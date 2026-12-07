"""Sum-of-squares query polynomials on z = e^s (``attention_score_transform: exp``), a learned mixture of exponentials
sum_r c_r e^(r s), and the square start h(z) = z^2 + 10^-4 (``attention_coefficient_initialization: square``), which
starts them at e^(2s) + 10^-4 with every square factor free to learn: their recipe rules, their start, a training step
on the row-power shift's blocked reference with its diagnostics, and the fused kernel's models against that reference.
The kernel arithmetic against FP64 is in test_shifted_polynomial_attention.py and
test_shifted_polynomial_key_width.py."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from scaffolds.transformer.attention.backends.reference import _score_transform_statistics
from scaffolds.transformer.attention.nonnegative_polynomial import (SQUARE_START_Q2, query_square_coefficients,
                                                                     square_start)
from scaffolds.transformer.configs import Config, ModelConfig, validate_config
from scaffolds.transformer.models import build_model
from scaffolds.transformer.tests.test_shifted_polynomial_attention import LOGIT_ATOL, _assert_models_agree
from scaffolds.transformer.tests.test_softplus_sos import _config

EXP = dict(attention_score_transform="exp", attention_head_rms_prescale="max_abs",
           attention_polynomial_shift="row_power", attention_coefficient_initialization="square")


def _exp_config(prefactor="none", **changes):
    return _config(0, **{**EXP, "attention_score_prefactor": prefactor, **changes})


@pytest.mark.parametrize("degree", (2, 4, 8, 12, 16))
def test_the_square_start_expands_to_z_squared_plus_q2_squared(degree):
    coefficients = np.asarray(query_square_coefficients(jnp.asarray(square_start(degree), jnp.float32), degree))
    expected = np.zeros(degree + 1)
    expected[0], expected[2] = SQUARE_START_Q2 ** 2, 1.0
    np.testing.assert_allclose(coefficients, expected, atol=2e-7)


@pytest.mark.parametrize("degree", (2, 8, 16))
def test_every_square_factor_learns_from_the_square_start(degree):
    """q2 = 0 is a saddle: dh/dq2_j = 2 q2(z) z^j vanishes, so its factors' biases would never move. From the square
    start every bias, q1's and q2's, has a nonzero gradient."""
    z = jnp.asarray([0.25, 1.0, 3.0], jnp.float32)

    def kernel_sum(bias):
        coefficients = query_square_coefficients(bias, degree)
        return jnp.sum(jnp.polyval(coefficients[::-1], z))

    gradient = np.asarray(jax.grad(kernel_sum)(jnp.asarray(square_start(degree), jnp.float32)))
    assert np.all(gradient != 0.0), gradient
    # The old start, q2 = 0, left every q2 bias (entries half + 1 onward) without a gradient.
    saddle = np.asarray(square_start(degree))
    saddle[degree // 2 + 1] = -1.0
    assert np.all(np.asarray(jax.grad(kernel_sum)(jnp.asarray(saddle, jnp.float32)))[degree // 2 + 1:] == 0.0)


@pytest.mark.parametrize("prefactor", ("none", "softplus"))
def test_every_query_starts_at_the_square_start(prefactor):
    """Each layer's generator: its bias at the square start and its amplitude zero, so every query's coefficients are
    z^2 + 10^-4's whatever the projection draws: the kernel e^(2s) + 10^-4, or softplus(s) times it."""
    params = nnx.state(build_model(_exp_config(prefactor).model, 42), nnx.Param)
    flat = {"/".join(map(str, path)): np.asarray(value[...]) for path, value in nnx.to_flat_state(params)}
    (bias,) = [value for path, value in flat.items() if path.endswith("query_polynomial_bias")]
    (amplitude,) = [value for path, value in flat.items() if path.endswith("query_polynomial_amplitude")]
    # [layers, heads, factors]: two layers of two heads.
    assert bias.shape == amplitude.shape == (2, 2, 9)
    np.testing.assert_array_equal(bias, np.broadcast_to(np.asarray(square_start(8), np.float32), bias.shape))
    np.testing.assert_array_equal(amplitude, 0.0)


@pytest.mark.parametrize("prefactor", ("none", "softplus"))
def test_a_training_step_keeps_the_diagnostics_valid(prefactor):
    from scaffolds.transformer.training import loop
    from scaffolds.transformer.training.diagnostics import attention_diagnostics
    from scaffolds.transformer.training.state import create_state

    config = _exp_config(prefactor)
    batch = jnp.asarray(np.random.default_rng(9).integers(0, 32, (2, 9)), jnp.int32)
    state, loss, *_ = loop.train_step(create_state(config, jax.random.PRNGKey(0)), batch, jax.random.PRNGKey(0))
    assert np.isfinite(float(loss))
    report = attention_diagnostics(state, config, np.asarray(batch[:1]), {"selection": "test"})
    assert report["valid"], report["issues"]
    assert report["kernel_values"] == "row_power_shifted_query_polynomial_of_exp_scores" + (
        "" if prefactor == "none" else "_times_softplus_of_raw_scores")
    assert "z = exp(s)" in report["attention_formula"] and "starts at z^2 + 10^-4" in report["attention_formula"]
    assert report["coefficients"]["score_transform"]["transform"] == "exp"


def test_the_exp_input_runs_only_in_the_row_power_shifted_polynomial():
    with pytest.raises(ValueError, match="row-power shifted polynomial"):
        _config(0, **{**EXP, "attention_polynomial_shift": "none"})
    # exp of e^s is no kernel.
    with pytest.raises(ValueError, match="row-power shifted polynomial"):
        validate_config(Config(model=ModelConfig(
            vocab_size=32, max_seq_len=8, num_layers=1, hidden_size=16, num_heads=2, num_kv_heads=2, qk_head_dim=8,
            value_head_dim=8, intermediate_size=32, attention_backend="blocked", attention_degree=None,
            attention_normalization=False, attention_output_scaling="head_rms_norm",
            attention_head_rms_prescale="max_abs", attention_score_transform="exp", qk_norm=True,
            qk_norm_type="rms_norm", qk_norm_sharing="per_layer", qk_norm_head_scale=True,
            initialization="transformer_truncated_reference")))
    # e^s p(e^s) is the polynomial z p(z) in e^s, as softplus(s) p(softplus(s)) is the input power.
    with pytest.raises(ValueError, match="own input"):
        _exp_config("exp")
    with pytest.raises(ValueError, match="input power"):
        _config(1, **EXP)
    with pytest.raises(ValueError, match="attention_polynomial_shift"):
        _exp_config(attention_backend="mosaic", value_head_dim=64)


def test_the_square_start_belongs_to_tanh_query_square_factors():
    with pytest.raises(ValueError, match="square"):
        _config(0, attention_coefficient_parameterization="direct", attention_score_transform="identity",
                attention_coefficient_initialization="square")
    with pytest.raises(ValueError, match="square start"):
        _config(0, attention_coefficient_zero_constant=True, attention_coefficient_initialization="square")
    with pytest.raises(ValueError, match="Taylor or Hermite initialization"):
        _config(0, attention_coefficient_initialization="linear")
    # The Taylor start stays available on z = e^s: T_8(e^s), about exp(e^s).
    _config(0, **{**EXP, "attention_coefficient_initialization": "taylor"})


def test_the_decreasing_count_survives_the_overflow_of_exp_inputs():
    """Scores to 120, where e^s and its powers overflow FP32: the slope's sign comes from the reversed Horner sum in
    1/z, and matches FP64's sign of p'(z) = sum_r r c_r z^(r-1)."""
    rng = np.random.default_rng(5)
    degree = 8
    scores = jnp.asarray(rng.uniform(-5.0, 120.0, size=(1, 2, 4, 64)), jnp.float32)
    c = rng.normal(size=(1, 2, 4, degree + 1)).astype(np.float32)
    measured = jnp.ones((1, 1, 4, 64), bool)
    stats = _score_transform_statistics(scores, jnp.exp(scores), measured, lambda r: jnp.asarray(c[..., r, None]),
                                        degree, scaled_slope=True)
    with jax.enable_x64(True):
        s = jnp.asarray(scores, jnp.float64)
        # sum_r r c_r z^(r-1) / max(1, z)^(M-1) in log units: the same sign, representable in FP64 too.
        slope = sum(r * jnp.asarray(c[..., r, None], jnp.float64) * jnp.exp((r - 1) * s - (degree - 1)
                                                                          * jnp.maximum(s, 0.0))
                    for r in range(1, degree + 1))
        expected = np.asarray(jnp.sum(slope < 0, axis=(0, 2, 3)))
    np.testing.assert_array_equal(np.asarray(stats["score_transform_decreasing_count"]), expected)


@pytest.mark.gpu
@pytest.mark.parametrize("amplitude", (0.0, 0.5))
@pytest.mark.parametrize("prefactor", ("none", "softplus"))
def test_fused_exp_input_model_matches_the_blocked_shifted_model(prefactor, amplitude):
    """At the square start (amplitude zero) and off it (amplitude 0.5, so the generator's gradients are exercised)."""
    assert jax.default_backend() == "gpu"
    blocked, fused = (_exp_config(prefactor, attention_backend=backend,
                                  attention_coefficient_amplitude_initial=amplitude) for backend in ("blocked", "fused"))
    _assert_models_agree(fused, blocked, rtol=2e-4, grad_rtol=2e-3, grad_atol=1e-3, logit_atol=LOGIT_ATOL)
