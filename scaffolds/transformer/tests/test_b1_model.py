"""B1's training interface, parameter ownership, initialization and control parity."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from scaffolds.transformer.acceptance import matches_softmax_backbone_initialization
from scaffolds.transformer.configs import config_to_dict, validate_config
from scaffolds.transformer.configs.loader import config_dicts_equal
from scaffolds.transformer.models import build_model, model_parameter_count
from scaffolds.transformer.tests.test_training import tiny_config
from scaffolds.transformer.training import loop
from scaffolds.transformer.training.diagnostics import attention_diagnostics
from scaffolds.transformer.training.optim import make_optimizer
from scaffolds.transformer.training.state import create_state


def config_for(path, mode="full", cutoff=6., learned=True):
    config = tiny_config(path)
    config.model = replace(
        config.model, attention_backend="blocked", attention_blocked_implementation="strips",
        attention_b1=mode, attention_b1_cutoff=cutoff, attention_b1_learn_cutoff=learned,
        attention_normalization=mode in ("none", "gated_softmax"),
        qk_norm=True, qk_norm_type="rms_norm", qk_norm_sharing="per_layer", qk_norm_head_scale=True,
        initialization="transformer_truncated_reference")
    validate_config(config)
    return config


def test_initial_control_parity(tmp_path):
    tokens = jnp.arange(16).reshape(4, 4)
    full = config_for(tmp_path)
    matches_softmax_backbone_initialization(full)
    logits = build_model(full.model, 42)(tokens)
    for mode, learned in (("degree8", True), ("full", False)):
        other = build_model(config_for(tmp_path, mode, 6., learned).model, 42)
        np.testing.assert_allclose(other(tokens), logits, rtol=1e-6, atol=1e-7)
    gated = build_model(config_for(tmp_path, "gated_softmax", None, False).model, 42)
    plain = build_model(config_for(tmp_path, "none", None, False).model, 42)
    np.testing.assert_allclose(gated(tokens), plain(tokens), rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("mode,cutoff,learned", [
    ("full", 6., True), ("degree8", 6., True), ("full", 8., False), ("gated_softmax", None, False)])
def test_parameters_and_first_step(tmp_path, mode, cutoff, learned):
    config = config_for(tmp_path, mode, cutoff, learned)
    base = config_for(tmp_path, "none", None, False)
    model = config.model
    bands = 2 if mode == "full" else 1
    extra = model.num_layers * model.num_heads * ((model.hidden_size + 1) * bands + int(learned))
    assert model_parameter_count(model) == model_parameter_count(base.model) + extra
    state = create_state(config, jax.random.key(13))
    params = state.params
    assert params["b1_kernel"].shape == (model.num_layers, model.num_heads, model.hidden_size, bands)
    assert params["b1_kernel"].dtype == jnp.float32
    assert ("b1_cutoff_bias" in params) == learned
    np.testing.assert_array_equal(params["b1_kernel"][...], 0.)
    batch = jnp.arange(20).reshape(4, 5) % 16
    after, loss, _ = loop.train_step(state, batch, jax.random.key(2), check_all_gradients=True)
    assert np.isfinite(float(loss))
    changed = np.asarray(after.params["b1_kernel"][...]) != 0.
    assert np.all(changed.any(axis=(0, 1, 2)))
    report = attention_diagnostics(after, config, batch[:1], {})
    assert np.all(np.asarray(report["coefficients"]["kernel_l2"]) > 0.)
    if learned:
        assert np.any(np.asarray(after.params["b1_cutoff_bias"][...]) != np.asarray(params["b1_cutoff_bias"][...]))


def test_only_b1_projection_decays(tmp_path):
    config = config_for(tmp_path)
    params = create_state(config, jax.random.key(13)).params
    params["b1_kernel"][...] = jnp.ones_like(params["b1_kernel"][...])
    tx = make_optimizer(config)
    updates, _ = tx.update(jax.tree.map(jnp.zeros_like, params), tx.init(params), params)
    updated = optax.apply_updates(params, updates)
    assert np.all(np.asarray(updated["b1_kernel"][...]) < 1.)
    for name in ("b1_bias", "b1_cutoff_bias"):
        np.testing.assert_array_equal(updated[name][...], params[name][...])


def test_old_recipes_default_to_disabled(tmp_path):
    plain = config_to_dict(config_for(tmp_path, "none", None, False))
    legacy = {**plain, "model": {k: v for k, v in plain["model"].items() if not k.startswith("attention_b1")}}
    assert config_dicts_equal(legacy, plain)
    assert not config_dicts_equal(legacy, config_to_dict(config_for(tmp_path, "gated_softmax", None, False)))


@pytest.mark.parametrize("changes", [
    dict(attention_b1="unknown"), dict(attention_b1="none"), dict(attention_b1="gated_softmax"),
    dict(attention_b1_cutoff=0.), dict(attention_b1_cutoff=float("nan")), dict(attention_b1_learn_cutoff=1),
    dict(attention_normalization=True), dict(attention_output_scaling="head_rms_norm"),
    dict(attention_degree=8), dict(attention_score_prefactor="exp"), dict(attention_backend="fused"),
    dict(attention_blocked_implementation="scan"), dict(attention_forget_gate=True), dict(dropout=0.1)])
def test_invalid_combinations(tmp_path, changes):
    with pytest.raises(ValueError):
        replace(config_for(tmp_path).model, **changes)
