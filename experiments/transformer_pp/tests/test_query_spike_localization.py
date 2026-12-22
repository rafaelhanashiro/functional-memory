"""Check a frozen-state probe against the uninstrumented training gradient."""
import json

import jax
import numpy as np
import optax

from experiments.transformer_pp.query_spike_localization import localize
from scaffolds.transformer.configs import Config, ModelConfig, validate_config
from scaffolds.transformer.training.loop import loss_and_grads
from scaffolds.transformer.training.optim import split_coefficient_params
from scaffolds.transformer.training.state import create_state


def test_localize():
    config = Config()
    config.model = ModelConfig(
        vocab_size=16, max_seq_len=4, num_layers=2, hidden_size=8, num_heads=2, num_kv_heads=2,
        qk_head_dim=2, value_head_dim=4, intermediate_size=12, attention_backend="blocked",
        attention_degree=4, attention_normalization=False, attention_output_scaling="head_rms_norm",
        attention_head_rms_prescale="max_abs", attention_coefficients="learned",
        attention_coefficient_sharing="per_head", attention_coefficient_conditioning="query",
        attention_coefficient_activation="tanh", attention_coefficient_kernel_weight_decay=True,
        attention_coefficient_scale="factorial", attention_coefficient_amplitude_scale="factorial",
        qk_norm=True, qk_norm_type="rms_norm", qk_norm_sharing="per_layer", qk_norm_head_scale=True,
    )
    config.data.synthetic_vocab_size, config.data.sequence_length, config.data.batch_size = 16, 5, 8
    config.train.micro_batch_size = 1
    config.train.dtype = "float32"
    config.optim.coefficient_substeps, config.optim.coefficient_batch_mode = 4, "split"
    validate_config(config)
    state = create_state(config, jax.random.PRNGKey(0))
    batch = jax.random.randint(jax.random.PRNGKey(1), (2, 1, 5), 0, 16)
    rngs = jax.random.split(jax.random.PRNGKey(2), 2)
    report = localize(state, batch, rngs, config, target=(0, 1, 0, 1))
    json.dumps(report, allow_nan=False)
    loss, grads = jax.jit(loss_and_grads)(state, batch[:, 0], rngs[0])
    coeffs, backbone = split_coefficient_params(grads)
    np.testing.assert_allclose(report["nll"], loss, atol=1e-5)
    np.testing.assert_allclose(report["coefficient_norm"], optax.tree.norm(coeffs), rtol=5e-4)
    np.testing.assert_allclose(report["backbone_norm"], optax.tree.norm(backbone), rtol=5e-4)
    assert "max_bias" in report["rows"][0]["criteria"]
    row = next(x for x in report["rows"] if "target" in x["criteria"])
    assert row["coordinate"] == [0, 1, 0, 1]
    np.testing.assert_allclose(row["native_weight"], row["reconstructed_weight"], rtol=1e-5)
    assert any(x["backbone_norm_without_row"] != report["backbone_norm"] for x in report["rows"])
    for x in report["rows"]:
        np.testing.assert_allclose(x["nll_without_row"], report["nll"], atol=1e-6)
