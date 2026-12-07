"""Tests for configurable initial QK RMSNorm per-head score scale (qk_norm_head_scale_initial)."""

from __future__ import annotations

import math

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.transformer.configs import config_to_dict, validate_config
from scaffolds.transformer.configs.base import Config, DataConfig, ModelConfig, OptimConfig, TrainConfig
from scaffolds.transformer.configs.loader import config_dicts_equal
from scaffolds.transformer.models import build_model
from scaffolds.transformer.training.diagnostics import attention_identity


def _model(**overrides) -> ModelConfig:
    base = dict(
        vocab_size=64,
        max_seq_len=32,
        hidden_size=64,
        num_layers=2,
        num_heads=2,
        num_kv_heads=2,
        intermediate_size=128,
        attention_backend="blocked",
        attention_blocked_implementation="scan",
        attention_normalization=False,
        attention_output_scaling="head_rms_norm",
        attention_head_rms_prescale="max_abs",
        attention_exp_shift="row_max",
        attention_degree=None,
        qk_norm=True,
        qk_norm_type="rms_norm",
        qk_norm_sharing="per_layer",
        qk_norm_initial_scale=None,
        qk_norm_head_scale=True,
        qk_norm_head_scale_initial=1.0,
        initialization="transformer_reference",
    )
    base.update(overrides)
    return ModelConfig(**base)


def _train_config(model: ModelConfig) -> Config:
    return Config(
        model=model,
        data=DataConfig(sequence_length=model.max_seq_len + 1, synthetic_vocab_size=model.vocab_size),
        optim=OptimConfig(),
        train=TrainConfig(seed=42),
    )


@pytest.mark.parametrize("scale", [1.5, 2.0, 3.0, 4.0])
def test_qk_norm_head_scale_initial_sets_log_scale_and_scales_scores(scale):
    cfg_unit = _train_config(_model(qk_norm_head_scale_initial=1.0))
    cfg_scaled = _train_config(_model(qk_norm_head_scale_initial=scale))
    validate_config(cfg_unit)
    validate_config(cfg_scaled)

    m_unit = build_model(cfg_unit.model, 42)
    m_scaled = build_model(cfg_scaled.model, 42)

    assert np.allclose(np.asarray(m_unit.qk_norm_head_log_scale[...]), 0.0)
    assert np.allclose(np.asarray(m_scaled.qk_norm_head_log_scale[...]), math.log(scale), atol=1e-6)

    # Confirm attention_identity records the initial scale and formula clause accurately.
    ident_unit = attention_identity(cfg_unit)
    ident_scaled = attention_identity(cfg_scaled)
    assert ident_unit["qk_norm_head_scale_initial"] == pytest.approx(1.0)
    assert "initially zero" in ident_unit["attention_score_formula"]
    assert ident_scaled["qk_norm_head_scale_initial"] == pytest.approx(scale)
    assert f"initially log({scale:g})" in ident_scaled["attention_score_formula"]

    # Confirm the logits match manually setting log_scale = log(scale) on the unit model.
    tokens = (jnp.arange(32, dtype=jnp.int32) * 3) % 64
    tokens = tokens[None, :]
    m_unit.qk_norm_head_log_scale[...] = jnp.full_like(m_unit.qk_norm_head_log_scale[...], math.log(scale))
    np.testing.assert_allclose(np.asarray(m_scaled(tokens)), np.asarray(m_unit(tokens)), rtol=1e-6, atol=1e-6)


def test_qk_norm_head_scale_initial_validation_and_loader_default():
    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            validate_config(_train_config(_model(qk_norm_head_scale_initial=bad)))
    with pytest.raises(ValueError):
        validate_config(_train_config(_model(qk_norm_head_scale=False, qk_norm_head_scale_initial=2.0)))

    # Historical recipes without qk_norm_head_scale_initial equal explicit 1.0.
    raw = config_to_dict(_train_config(_model(qk_norm_head_scale_initial=1.0)))
    legacy = {k: (dict(v) if isinstance(v, dict) else v) for k, v in raw.items()}
    legacy["model"].pop("qk_norm_head_scale_initial")
    assert config_dicts_equal(raw, legacy)


def test_token_scale_starts_at_configured_head_scale_initial():
    cfg_static = _train_config(_model(qk_norm_head_scale_initial=2.0))
    cfg_token = _train_config(
        _model(
            qk_norm_head_scale_initial=2.0,
            qk_norm_token_scale="cosine",
            qk_norm_token_scale_kernel_weight_decay=True,
        )
    )
    validate_config(cfg_static)
    validate_config(cfg_token)
    m_static = build_model(cfg_static.model, 42)
    m_token = build_model(cfg_token.model, 42)
    tokens = ((jnp.arange(32, dtype=jnp.int32) * 5 + 1) % 64)[None, :]
    np.testing.assert_allclose(np.asarray(m_token(tokens)), np.asarray(m_static(tokens)), rtol=1e-6, atol=1e-6)


@pytest.mark.gpu
def test_gpu_qk_head_scale_initial():
    if not any(d.platform == "gpu" for d in jax.devices()):
        pytest.skip("GPU required")
    common = dict(
        vocab_size=64,
        max_seq_len=128,
        hidden_size=128,
        num_layers=2,
        num_heads=2,
        num_kv_heads=2,
        intermediate_size=256,
        attention_normalization=False,
        attention_output_scaling="head_rms_norm",
        attention_head_rms_prescale="max_abs",
        attention_exp_shift="row_max",
        attention_degree=None,
        qk_norm=True,
        qk_norm_type="rms_norm",
        qk_norm_sharing="per_layer",
        qk_norm_initial_scale=None,
        qk_norm_head_scale=True,
        qk_norm_head_scale_initial=3.0,
        initialization="transformer_reference",
    )
    m_ref = build_model(ModelConfig(**common, attention_backend="blocked", attention_blocked_implementation="scan"), 7)
    m_fused = build_model(ModelConfig(**common, attention_backend="fused", attention_blocked_implementation="scan"), 7)
    tokens = (jnp.arange(128, dtype=jnp.int32) % 64)[None, :]
    targets = ((jnp.arange(128, dtype=jnp.int32) + 1) % 64)[None, :]

    def loss_fn(model):
        logits = model(tokens).astype(jnp.float32)
        return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits), targets[..., None], axis=-1))

    l_ref, g_ref = nnx.value_and_grad(loss_fn)(m_ref)
    l_fused, g_fused = nnx.value_and_grad(loss_fn)(m_fused)
    assert np.isfinite(float(l_fused))
    np.testing.assert_allclose(float(l_fused), float(l_ref), rtol=2e-2, atol=2e-2)
    g_scale = np.asarray(g_fused.qk_norm_head_log_scale[...])
    assert np.isfinite(g_scale).all()
    assert float(np.max(np.abs(g_scale))) > 0.0
