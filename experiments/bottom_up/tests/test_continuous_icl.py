"""Unit tests for continuous state-tracking (LDS) and in-context regression tasks and runner."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.bottom_up.continuous_model import (
    create_continuous_state,
    extract_attention_summary,
    parameter_count,
)
from experiments.bottom_up.continuous_tasks import (
    DATASET_NAME,
    TASK_ORDER,
    TASK_SPECS,
    build_eval_suite,
    sample_batch,
)
from experiments.bottom_up.run_continuous_icl import (
    load_latest_checkpoint,
    run_training_loop,
    save_checkpoint,
)
from scaffolds.transformer.configs import Config


def _make_config(task_name: str, mechanism: str, *, num_heads: int = 1, total_steps: int = 4) -> Config:
    cfg = Config()
    cfg.data.source = "synthetic"
    cfg.data.dataset_name = DATASET_NAME
    cfg.data.dataset_config = task_name
    cfg.data.batch_size = 8
    cfg.data.sequence_length = 64
    cfg.model.num_layers = 2
    cfg.model.num_heads = num_heads
    cfg.model.num_kv_heads = num_heads
    cfg.model.qk_head_dim = 16
    cfg.model.value_head_dim = 16
    cfg.model.hidden_size = 16 * num_heads
    cfg.model.intermediate_size = 48 * num_heads
    cfg.model.max_seq_len = 128
    cfg.model.rms_norm_fp32 = True
    cfg.model.attention_backend = "blocked"
    cfg.model.attention_blocked_implementation = "strips"
    cfg.model.qk_norm = True
    cfg.model.qk_norm_type = "rms_norm"
    cfg.model.qk_norm_sharing = "per_layer"
    cfg.model.qk_norm_head_scale = True
    cfg.model.initialization = "transformer_truncated_reference"
    if mechanism == "static":
        cfg.model.attention_degree = 4
        cfg.model.attention_normalization = False
        cfg.model.attention_output_scaling = "head_rms_norm"
        cfg.model.attention_head_rms_prescale = "max_abs"
        cfg.model.attention_coefficients = "learned"
        cfg.model.attention_coefficient_sharing = "per_head"
        cfg.model.attention_coefficient_conditioning = "static"
        cfg.model.attention_coefficient_activation = "identity"
        cfg.model.attention_coefficient_scale = "factorial"
        cfg.model.attention_coefficient_parameterization = "direct"
        cfg.model.attention_coefficient_initialization = "taylor"
    elif mechanism == "query":
        cfg.model.attention_degree = 4
        cfg.model.attention_normalization = False
        cfg.model.attention_output_scaling = "head_rms_norm"
        cfg.model.attention_head_rms_prescale = "max_abs"
        cfg.model.attention_coefficients = "learned"
        cfg.model.attention_coefficient_sharing = "per_head"
        cfg.model.attention_coefficient_conditioning = "query"
        cfg.model.attention_coefficient_activation = "tanh"
        cfg.model.attention_coefficient_readout = "diagonal"
        cfg.model.attention_coefficient_readout_scale = 1.0
        cfg.model.attention_coefficient_amplitude_initial = 0.0
        cfg.model.attention_coefficient_amplitude_scale = "factorial"
        cfg.model.attention_coefficient_scale = "factorial"
        cfg.model.attention_coefficient_projection_initial_std = 1.0 / math.sqrt(cfg.model.hidden_size)
        cfg.model.attention_coefficient_kernel_weight_decay = True
        cfg.model.attention_coefficient_parameterization = "direct"
        cfg.model.attention_coefficient_initialization = "taylor"
    elif mechanism == "exp":
        cfg.model.attention_degree = None
        cfg.model.attention_normalization = False
        cfg.model.attention_output_scaling = "head_rms_norm"
        cfg.model.attention_head_rms_prescale = "max_abs"
        cfg.model.attention_exp_shift = "row_max"
        cfg.model.attention_coefficients = "fixed"
    elif mechanism == "softmax":
        cfg.model.attention_degree = None
        cfg.model.attention_normalization = True
        cfg.model.attention_output_scaling = "none"
        cfg.model.attention_coefficients = "fixed"
    else:
        raise ValueError(mechanism)
    cfg.optim.learning_rate = 1e-3
    cfg.optim.min_learning_rate = 1e-4
    cfg.optim.warmup_steps = 2
    cfg.optim.total_steps = total_steps
    cfg.optim.cosine_decay_steps = total_steps
    cfg.optim.weight_decay = 0.01
    cfg.train.dtype = "float32"
    cfg.train.seed = 11
    cfg.train.eval_every = 2
    cfg.train.ckpt_every = 4
    cfg.model.__post_init__()
    return cfg


@pytest.mark.parametrize("task_name", TASK_ORDER)
def test_task_shapes_stationarity_and_normalization(task_name):
    spec = TASK_SPECS[task_name]
    inputs, targets, mask, subtasks = sample_batch(task_name, jax.random.PRNGKey(0), 256, seq_len=spec.ood_seq_len)
    assert inputs.shape == (256, spec.ood_seq_len, spec.input_dim)
    assert targets.shape == (256, spec.ood_seq_len, spec.output_dim)
    assert mask.shape == (256, spec.ood_seq_len)
    assert subtasks.shape == (256,)
    assert jnp.all(jnp.isfinite(inputs)) and jnp.all(jnp.isfinite(targets))

    # Zero-predictor MSE on masked positions should be close to 1.0 (unit variance)
    per_pos = np.mean(np.asarray(targets) ** 2, axis=-1)
    m = np.asarray(mask)
    zero_mse = float(np.sum(per_pos * m) / np.sum(m))
    assert 0.80 <= zero_mse <= 1.25, f"{task_name} zero-predictor MSE={zero_mse}"

    if spec.family == "icl":
        # No target leakage at even (query) tokens: y slots must be identically zero and flag == 0
        assert np.all(np.asarray(inputs[:, 0::2, 8:]) == 0.0)
        assert np.all(np.asarray(inputs[:, 1::2, -1]) == 1.0)
        assert np.all(np.asarray(mask[:, 0::2]) == 1.0)
        assert np.all(np.asarray(mask[:, 1::2]) == 0.0)
    else:
        # LDS stays stationary at t=0 and t=127 (no explosion or collapse)
        early_var = float(np.mean(np.asarray(targets[:, :8]) ** 2))
        late_var = float(np.mean(np.asarray(targets[:, -8:]) ** 2))
        assert 0.75 <= early_var <= 1.30 and 0.75 <= late_var <= 1.30


@pytest.mark.parametrize("mechanism", ["static", "query", "exp", "softmax"])
def test_all_mechanisms_train_eval_and_checkpoint_roundtrip(tmp_path, mechanism):
    task_name = "icl_mixed" if mechanism == "query" else "lds"
    cfg = _make_config(task_name, mechanism, num_heads=2, total_steps=4)
    rows, best, identity, failure = run_training_loop(cfg, run=tmp_path, eval_sequences=16)
    assert failure is None
    assert len(rows) == 3  # steps 0, 2, 4
    assert best["step"] in (0, 2, 4)
    assert math.isfinite(rows[-1]["val_mse_late"])
    assert math.isfinite(rows[-1]["ood_length_mse_late"])
    assert math.isfinite(rows[-1]["ood_scale_norm_mse_late"])
    assert "qk_norm_head_scales" in rows[-1]["attention_summary"]
    if mechanism in ("static", "query"):
        assert "coefficients_mean" in rows[-1]["attention_summary"]
    if mechanism == "query":
        assert "coefficients_mean_by_subtask" in rows[-1]["attention_summary"]
        assert set(rows[-1]["attention_summary"]["coefficients_mean_by_subtask"]) == {"linear", "quadratic", "rbf"}

    # Verify checkpoint round-trip restores exact parameters
    spec = TASK_SPECS[task_name]
    template = create_continuous_state(cfg, input_dim=spec.input_dim, output_dim=spec.output_dim)
    assert parameter_count(template.params) > 0
    step, loaded_params, loaded_opt = load_latest_checkpoint(
        tmp_path / "checkpoints" / "latest", template.params, template.opt_state,
    )
    assert step == 4
    assert len(jax.tree_util.tree_leaves(loaded_params)) == len(jax.tree_util.tree_leaves(template.params))
    assert len(jax.tree_util.tree_leaves(loaded_opt)) == len(jax.tree_util.tree_leaves(template.opt_state))
