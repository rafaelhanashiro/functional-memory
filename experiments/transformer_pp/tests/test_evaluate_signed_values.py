"""The diagnostic captures ordinary model activations and leaves native predictions unchanged."""
from dataclasses import replace

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from experiments.transformer_pp.evaluate_calibration_mean import sequence_nll
from experiments.transformer_pp.evaluate_signed_values import make_evaluator
from scaffolds.transformer.configs import Config
from scaffolds.transformer.models.registry import build_model


def test_capture_keeps_native_loss_and_layer_heads():
    base = Config().model
    cfg = replace(base, vocab_size=64, hidden_size=32, num_heads=2, num_kv_heads=2,
                  qk_head_dim=16, value_head_dim=16, intermediate_size=32, max_seq_len=16,
                  num_layers=2, remat=False, attention_backend="blocked", attention_degree=2,
                  attention_coefficients="learned", attention_coefficient_conditioning="static",
                  attention_coefficient_sharing="per_head", attention_coefficient_scale="factorial",
                  attention_normalization=False, attention_output_scaling="head_rms_norm")
    model = build_model(cfg, nnx.Rngs(params=42, dropout=42))
    for _, module in nnx.iter_graph(model):
        if isinstance(module, nnx.Module) and hasattr(module, "dtype"):
            module.dtype = jnp.bfloat16
    graph, params = nnx.split(model, nnx.Param)
    row = jnp.arange(17, dtype=jnp.int32)[None]
    native = jax.jit(lambda state: sequence_nll(nnx.merge(graph, state)(row[:, :-1]), row))(params)
    nll, stats = make_evaluator(graph)(params, row)
    np.testing.assert_allclose(nll, native, rtol=1e-5)
    assert stats["causal_entry_count"].shape == (2, 1, 2)
    np.testing.assert_array_equal(stats["causal_entry_count"], 16 * 17 // 2)
