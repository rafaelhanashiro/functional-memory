"""Check recorded LM band exponents and the W&B summaries derived from them."""

from dataclasses import replace
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.transformer.configs import Config, ModelConfig, validate_config
from scaffolds.transformer.training import tracking
from scaffolds.transformer.training.diagnostics import (
    attention_diagnostics, attention_identity, band_normalization_report, fixed_diagnostic_sample,
)
from scaffolds.transformer.training.state import create_state


@pytest.mark.parametrize(("mode", "expected_norm"), [
    ("tpa_geom", "geometric_l1_l2"), ("exp_geom", "geometric_l1_l2"),
    ("tpa_l1", "l1"), ("mos", "l1"), ("tpa_l2", "l2"), ("exp_l2", "l2"),
])
def test_lm_bea_diagnostics(mode, expected_norm):
    geom = expected_norm == "geometric_l1_l2"
    model = ModelConfig(
        vocab_size=16, max_seq_len=8, num_layers=2, hidden_size=8, num_heads=2, num_kv_heads=2,
        qk_head_dim=4, value_head_dim=4, intermediate_size=12, attention_backend="blocked",
        attention_blocked_implementation="strips", attention_normalization=False, qk_norm=True,
        qk_norm_type="rms_norm", qk_norm_sharing="per_layer", qk_norm_head_scale=True,
        qk_norm_head_scale_initial=.25, initialization="transformer_reference", attention_b1=mode,
    )
    config = Config(model=model)
    config.data.sequence_length = 9
    config.data.synthetic_vocab_size = 16
    validate_config(config)
    identity = attention_identity(config)
    assert identity["attention_signed"] and identity["attention_kernel"] == mode
    assert identity["attention_coefficient_count"] == 2 * 2 * 2 * (8 + 1 + geom)
    assert identity["attention_coefficient_orders"] == [8, 1]
    assert identity["qk_norm_head_scale_initial"] == .25
    assert {mode, expected_norm} <= set(tracking.run_tags(config, {}))
    assert ("sigmoid(4 theta)" in identity["attention_formula"]) == geom
    assert ("relu(" in identity["attention_formula"]) == mode.startswith("tpa_")
    if not geom:
        assert f"Z(z) = ||z||_{expected_norm[-1]}" in identity["attention_formula"]

    state = create_state(config, jax.random.PRNGKey(3))
    assert ("b1_theta" in state.params) == geom
    if geom:
        np.testing.assert_array_equal(band_normalization_report(state.params)["effective"], np.full((2, 2, 2), .5))
        theta = jnp.arange(-4, 4, dtype=jnp.float32).reshape(2, 2, 2) / 8.
        state.params["b1_theta"][...] = theta

    # Signed weights, including negative sums, are valid for either normalization.
    state.params["b1_bias"][...] = jnp.broadcast_to(jnp.array([-1., -.25]), (2, 2, 2))
    report = attention_diagnostics(state, config, *fixed_diagnostic_sample(config))
    assert report["valid"], report["issues"]
    report = json.loads(json.dumps(report, allow_nan=False))
    assert report["kernel_values"] == "bea_signed_weights"
    assert report["layers"][0]["weight_sum_min"] < 0.
    assert "cutoff" not in report["coefficients"]
    assert report["coefficients"]["effective_coefficient_names"] == ["a8", "a1"]
    payload = tracking.attention_metrics(report)
    assert payload[f"attention/{mode}/coefficients/layer00/head01/a8/mean"] == -1.
    assert ("band_normalization" in report) == geom
    if geom:
        norms = report["band_normalization"]
        assert norms["axes"] == ["layer", "head", "band"] and norms["powers"] == [8, 1]
        np.testing.assert_array_equal(np.asarray(norms["raw"], np.float32), theta)
        alpha = np.asarray(jax.nn.sigmoid(4. * theta))
        np.testing.assert_array_equal(np.asarray(norms["effective"], np.float32), alpha)
        for i, power in enumerate((8, 1)):
            for name, reduce in (("mean", np.mean), ("min", np.min), ("max", np.max)):
                key = f"attention/{mode}/band_normalization/alpha_{power}/{name}"
                assert payload[key] == pytest.approx(reduce(alpha[..., i]))
    else:
        assert not any("band_normalization/" in key for key in payload)

    fused = replace(model, attention_backend="fused", qk_head_dim=64, value_head_dim=64, hidden_size=128)
    fused_identity = attention_identity(Config(model=fused))
    assert fused_identity["attention_implementation"] == "triton_bea"
    assert fused_identity["attention_b1_dot_precision"] == "mixed"


def test_nonfinite_theta_survives_diagnostic_serialization():
    report = band_normalization_report({"b1_theta": jnp.asarray([[[jnp.inf, -jnp.inf]]])})
    assert not report["finite"]
    assert json.loads(json.dumps(report, allow_nan=False))["raw"] == [[["Infinity", "-Infinity"]]]
