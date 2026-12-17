"""The low-degree attention controls use the same every-patch tasks as the base arms."""
from dataclasses import asdict, replace
from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest

from experiments.electricity import forecast, linear, prepare_horizon


def test_matched_recipes():
    names = set()
    for shape, heads, mode, seed in product(linear.SHAPES, (1, 2, 4), ("direct", "residual"), linear.SEEDS):
        ref = prepare_horizon.recipe("poly_base", heads, mode, seed, shape=shape)
        task = asdict(ref.data)
        for key in ("horizon_variant", "forecast_days", "forecast_layer", "day_embedding_std"):
            del task["dataset_config"][key]
        for variant in linear.VARIANTS:
            cfg = linear.recipe(variant, heads, mode, seed, shape=shape)
            names.add(cfg.train.wandb_run_name)
            task["dataset_config"]["linear_variant"] = variant
            assert asdict(cfg.data) == task
            assert cfg.optim == ref.optim
            assert cfg.train == replace(ref.train, wandb_run_name=cfg.train.wandb_run_name)
            model = cfg.model
            assert not model.attention_normalization and model.attention_output_scaling == "head_rms_norm"
            assert model.num_heads == model.num_kv_heads == heads
            assert model.hidden_size == heads * model.qk_head_dim == heads * model.value_head_dim == shape[1]
            assert model.num_layers == shape[0] and model.intermediate_size == 3 * shape[1]
            if variant == "linear":
                assert model.attention_coefficients == "fixed"
                assert model.attention_fixed_coefficients == (0., 1.)
                assert model.attention_degree == 1
            elif variant == "affine":
                assert model.attention_degree == 1 and model.attention_coefficients == "learned"
                assert model.attention_coefficient_conditioning == "static"
                assert model.attention_coefficient_sharing == "per_head"
            else:
                assert model == replace(ref.model, attention_degree=1 if variant == "query1" else 2)
    assert len(names) == 360


def test_linear_is_affine_without_constant():
    from scaffolds.transformer.models.architectures.continuous import build_continuous_model

    def network(variant):
        cfg = linear.recipe(variant, 2, "direct", 11, shape=(4, 128))
        return build_continuous_model(cfg.model, input_dim=9, output_dim=96, seed=11)

    x = jnp.asarray(np.random.default_rng(3).normal(size=(2, 5, 9)), dtype=jnp.float32)
    pure, affine, query = (network(v) for v in ("linear", "affine", "query1"))
    np.testing.assert_allclose(affine(x), query(x), atol=2e-6)
    assert float(jnp.max(jnp.abs(affine(x) - pure(x)))) > 1e-5
    coeff = affine.polynomial_coefficients
    coeff[...] = coeff[...].at[..., 0].set(0.)
    np.testing.assert_allclose(affine(x), pure(x), atol=2e-6)


@pytest.mark.parametrize("variant", linear.VARIANTS)
def test_forecast_update(variant):
    from scaffolds.transformer.models.architectures.continuous import create_continuous_state

    cfg = linear.recipe(variant, 2, "direct", 11, shape=(4, 128))
    cfg.model = replace(cfg.model, num_layers=1)
    state = create_continuous_state(cfg, input_dim=9, output_dim=96)
    update, predict, forward, _ = forecast.functions(state.graphdef, 8, "all", constant_feature=True)
    x = jnp.asarray(np.random.default_rng(7).normal(size=(2, 432)), dtype=jnp.float32)
    new, stats = update(state, x[:, :336], x[:, 336:], jnp.ones(2))
    assert int(new.step) == 1 and np.isfinite(stats).all() and stats[1] > 0
    full = forward(new.params, x[:, :336], False)
    assert full.shape == (2, 42, 96)
    np.testing.assert_allclose(full[:, 5], predict(new.params, x[:, :48]), atol=2e-5)


def test_grid():
    planned = list(linear.grid())
    assert len(planned) == len({name for name, _ in planned}) == 450
    coordinates = set()
    for i, (name, cfg) in enumerate(planned):
        settings = cfg["data"]["dataset_config"]
        model = cfg["model"]
        shape = linear.SHAPES[i % 3]
        variant = settings["linear_variant"]
        if i >= 360:
            assert variant == "gdn" and cfg["implementation"] == "native_fla"
            assert (settings["comparison_layers"], settings["comparison_width"]) == shape
            assert (model["num_layers"], model["hidden_size"]) == linear.native_recipe.SHAPES[shape][:2]
            assert cfg["reference"]["lock_sha256"] == linear.native_recipe.LOCK
        else:
            assert variant in linear.VARIANTS
            assert (model["num_layers"], model["hidden_size"]) == shape
        assert name == cfg["train"]["wandb_run_name"]
        assert ("ridge" in settings) == (settings["forecast_mode"] == "residual")
        coordinates.add((variant, shape, settings["forecast_mode"], model["num_heads"], cfg["train"]["seed"]))
    assert coordinates == set(product((*linear.VARIANTS, "gdn"), linear.SHAPES,
                                      ("direct", "residual"), (1, 2, 4), linear.SEEDS))
