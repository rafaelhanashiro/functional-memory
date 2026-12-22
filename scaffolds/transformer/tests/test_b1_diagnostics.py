"""Fixed-sample diagnostics, run identity and W&B tags for B1 and its controls."""

import json

import jax
import numpy as np
import pytest

from scaffolds.transformer.configs import Config, ModelConfig, validate_config
from scaffolds.transformer.training import tracking
from scaffolds.transformer.training.diagnostics import attention_diagnostics, attention_identity, fixed_diagnostic_sample
from scaffolds.transformer.training.numerics import is_signed_kernel
from scaffolds.transformer.training.state import create_state
from scaffolds.transformer.training.telemetry import parameter_group


@pytest.mark.parametrize(("mode", "learn", "cutoff"), [
    ("degree8", True, 6), ("full", True, 6), ("full", False, 8), ("gated_softmax", False, None),
])
def test_b1_diagnostics(mode, learn, cutoff):
    gated = mode == "gated_softmax"
    model = ModelConfig(
        vocab_size=16, max_seq_len=8, num_layers=2, hidden_size=8, num_heads=2, num_kv_heads=2,
        qk_head_dim=4, value_head_dim=4, intermediate_size=12, attention_backend="blocked",
        attention_blocked_implementation="strips", attention_normalization=gated, qk_norm=True,
        qk_norm_type="rms_norm", qk_norm_sharing="per_layer", qk_norm_head_scale=True,
        initialization="transformer_reference", attention_b1=mode, attention_b1_cutoff=cutoff,
        attention_b1_learn_cutoff=learn,
    )
    config = Config(model=model)
    config.data.sequence_length = 9
    config.data.synthetic_vocab_size = 16
    validate_config(config)

    identity = attention_identity(config)
    kernel = "gated_softmax" if gated else "b1_" + mode
    bands = 2 if mode == "full" else 1
    assert identity["attention_kernel"] == kernel
    assert identity["attention_degree"] == (None if gated else 8)
    assert identity.get("attention_signed", False) == is_signed_kernel(model) == (not gated)
    assert identity["attention_coefficient_count"] == 4 * (9 * bands + learn)
    assert parameter_group(("b1_kernel",)) == "attention_b1"
    tags = tracking.run_tags(config, {})
    activation = "coefficient_softplus" if gated else "coefficient_identity"
    assert {kernel, "coefficient_kernel_weight_decay", activation} <= set(tags)
    if not gated:
        assert f"b1_{'learned' if learn else 'fixed'}_r{cutoff}" in tags

    state = create_state(config, jax.random.PRNGKey(3))
    report = attention_diagnostics(state, config, *fixed_diagnostic_sample(config))
    assert report["valid"], report["issues"]
    json.dumps(report, allow_nan=False)
    assert report["kernel_values"] == ("row_max_shifted_exp" if gated else "b1_signed_weights")
    coefficients = report["coefficients"]
    assert coefficients["finite"]
    expected = [1, 0] if mode == "full" else [1]
    np.testing.assert_allclose(coefficients["effective_summary"]["mean"], np.broadcast_to(expected, (2, 2, bands)))
    np.testing.assert_array_equal(coefficients["kernel_l2"], np.zeros((2, 2, bands)))
    assert np.shape(coefficients["output_rms"]) == (2, 2)
    if not gated:
        np.testing.assert_allclose(coefficients["cutoff"], cutoff, rtol=1e-6)
        for name in ("active_fraction", "singleton_fraction"):
            values = np.asarray(coefficients[name])
            assert values.shape == (2, 2) and np.all((values > 0) & (values <= 1))
    else:
        assert "cutoff" not in coefficients
    metrics = tracking.attention_metrics(report)
    name = "gate" if gated else "a1"
    assert metrics[f"attention/{kernel}/coefficients/layer00/head01/{name}/mean"] == pytest.approx(1.)
