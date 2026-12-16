"""Paired initialization, causal day-specific reads and the full factorial design."""
import itertools

from flax import nnx
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.electricity import forecast, prepare_horizon as plans
from scaffolds.transformer.models.architectures.continuous import create_continuous_state


def test_grid():
    grid = list(plans.grid())
    assert len(grid) == len({name for name, _ in grid}) == 180
    actual = []
    for _, cfg in grid:
        model = cfg["model"]
        settings = cfg["data"]["dataset_config"]
        heads = model["num_heads"]
        assert heads * model["qk_head_dim"] == heads * model["value_head_dim"] == model["hidden_size"] == 128
        assert settings["objective"] == "all" and settings["constant_feature"]
        assert ("ridge" in settings) == (settings["forecast_mode"] == "residual")
        assert cfg["data"]["shuffle_seed"] == cfg["train"]["seed"]
        actual.append((settings["horizon_variant"], heads, settings["forecast_mode"], cfg["train"]["seed"]))
    assert set(actual) == set(itertools.product(plans.VARIANTS, (1, 2, 4), ("direct", "residual"), plans.SEEDS))


def model(variant, heads):
    cfg = plans.recipe(variant, heads, "direct", 11)
    state = create_continuous_state(cfg, input_dim=9, output_dim=96)
    return nnx.merge(state.graphdef, state.params)


@pytest.mark.parametrize("family,full,heads", [("poly", "poly_coeff", 4), ("exp", "exp_temp", 1)])
def test_controlled_reads(family, full, heads):
    x = jnp.asarray(np.random.default_rng(3).normal(size=(2, 5, 9)), dtype=jnp.float32)
    base = model(family + "_base", heads)
    query = model(family + "_query", heads)
    both = model(full, heads)
    # Zero amplitudes give identical kernel parameters at initialization.
    np.testing.assert_allclose(both(x), query(x), atol=2e-6)
    if family == "poly":
        for network in [base, query, both]:
            a = network.query_polynomial_amplitude
            a[...] = jnp.full_like(a[...], .6)
    else:
        both.temperature_amplitude[...] = jnp.full((heads,), .6)
    pred = both(x)
    assert pred.shape == (2, 5, 96) and np.isfinite(pred).all()
    assert float(jnp.max(jnp.abs(pred - query(x)))) > 1e-5
    np.testing.assert_allclose(pred[:, 2], both(x[:, :3], last_only=True), atol=2.e-5)
    # Perturb day 2 only. No other day or earlier input position may receive its features.
    both.day_embedding[...] = both.day_embedding[...].at[1].add(1.)
    diff = both(x) - pred
    assert jnp.max(jnp.abs(diff[..., 24:48])) > 1e-5
    np.testing.assert_allclose(diff[..., :24], 0, atol=1e-6)
    np.testing.assert_allclose(diff[..., 48:], 0, atol=1e-6)
    query.day_embedding[...] = jnp.zeros_like(query.day_embedding[...])
    np.testing.assert_allclose(base(x), query(x), atol=2e-6)


def test_residual_replaces_offset():
    cfg = plans.recipe("poly_coeff", 2, "residual", 23)
    state = create_continuous_state(cfg, input_dim=9, output_dim=96)
    x = jnp.arange(48, dtype=jnp.float32).reshape(2, 24) / 10
    weights = jnp.zeros((3, 24, 96)).at[:, 0].set(1.)
    _, _, direct, _ = forecast.functions(state.graphdef, 8, "all", constant_feature=True)
    _, _, residual, _ = forecast.functions(state.graphdef, 8, "all", constant_feature=True, ridge_weights=weights)
    pred = residual(state.params, x, False)
    _, means, _ = forecast.features(x, 8)
    expected = direct(state.params, x, False) - means + x[:, None, :1]
    np.testing.assert_allclose(pred, expected, atol=1e-6)
    np.testing.assert_allclose(pred[:, -1], residual(state.params, x, True), atol=1e-6)


def test_scaled_grid_matches_original_design():
    from collections import Counter
    from dataclasses import asdict

    counts = Counter()
    names = set()
    for name, cfg in plans.grid(scaled=True):
        model, train, opt = cfg["model"], cfg["train"], cfg["optim"]
        layer, width, heads = model["num_layers"], model["hidden_size"], model["num_heads"]
        settings = cfg["data"]["dataset_config"]
        variant, mode = settings["horizon_variant"], settings["forecast_mode"]
        counts[(layer, width), variant, heads, mode, train["seed"]] += 1
        names.add(name)
        assert name == train["wandb_run_name"] and f"-l{layer}d{width}-" in name
        assert cfg["data"] == asdict(plans.recipe(variant, heads, mode, train["seed"]).data)
        assert model["intermediate_size"] == 3 * width
        assert model["num_kv_heads"] == heads
        assert heads * model["qk_head_dim"] == heads * model["value_head_dim"] == width
        assert model["attention_degree"] == (4 if variant.startswith("poly") else None)
        assert model["attention_backend"] == "blocked" and model["attention_blocked_implementation"] == "strips"
        assert opt["learning_rate"] == 1.e-4 and opt["total_steps"] == 10000
        assert train["eval_every"] == 500 and train["micro_batch_size"] == 64
    expected = itertools.product(((8, 256), (12, 384)), plans.VARIANTS, (1, 2, 4),
                                 ("direct", "residual"), plans.SEEDS)
    assert len(names) == 360
    assert counts == Counter(expected)
