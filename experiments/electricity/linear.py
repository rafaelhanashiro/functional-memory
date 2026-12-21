"""Electricity controls for fixed linear and low-degree learned attention."""
import argparse
from dataclasses import replace
from itertools import product

from experiments.electricity import horizon_ridge, native_recipe, prepare, prepare_horizon
from scaffolds.transformer.configs import config_to_dict, validate_config

VARIANTS = ("linear", "affine", "query1", "query2")
SHAPES = (prepare_horizon.ORIGINAL, *prepare_horizon.LARGER)
SEEDS = prepare_horizon.SEEDS


def fixed(cfg):
    """Use the exact linear score p(s) = s in an unnormalized forecast recipe."""
    # The default degree-one Taylor polynomial would include a constant term.
    model = replace(cfg.model, attention_degree=1, attention_exp_shift="none",
                    attention_coefficients="fixed", attention_fixed_coefficients=(0., 1.),
                    attention_coefficient_sharing="global", attention_coefficient_scale="none")
    settings = dict(cfg.data.dataset_config, linear_variant="linear")
    return replace(cfg, model=model, data=replace(cfg.data, dataset_config=settings))


def recipe(variant, heads, mode, seed, *, shape):
    """Match the day-independent controls, including the training-only ridge fit."""
    if variant not in VARIANTS or heads not in (1, 2, 4) or mode not in ("direct", "residual"):
        raise ValueError("Unknown linear forecasting comparison")
    if shape not in SHAPES:
        raise ValueError("Unknown forecasting shape")
    depth, width = shape
    rate = .001 if shape == prepare_horizon.ORIGINAL else .0001
    family = "query" if variant in ("query1", "query2") else "static"
    cfg = prepare.neural(family, "all", seed, rate, depth=depth, width=width,
                         constant_feature=True, degree=2 if variant == "query2" else 1)
    dim = width // heads
    cfg.model = replace(cfg.model, num_heads=heads, num_kv_heads=heads, qk_head_dim=dim, value_head_dim=dim)
    if variant == "linear":
        cfg = fixed(cfg)
    settings = cfg.data.dataset_config
    settings.update(linear_variant=variant, forecast_mode=mode)
    if mode == "residual":
        settings["ridge"] = horizon_ridge.RECIPE.copy()
    cfg.train.wandb_run_name = f"electricity-linear-l{depth}d{width}-{variant}-{mode}-h{heads}-s{seed}-split-variance"
    validate_config(cfg)
    return cfg


def grid():
    """Each consecutive triple compares the three scales for one setting."""
    axes = SEEDS, (1, 4, 2), ("residual", "direct")
    for seed, heads, mode, variant, shape in product(*axes, VARIANTS, SHAPES):
        cfg = recipe(variant, heads, mode, seed, shape=shape)
        yield cfg.train.wandb_run_name, config_to_dict(cfg)
    for seed, heads, mode, shape in product(*axes, SHAPES):
        cfg = native_recipe.gdn_recipe(heads, mode, seed, shape=shape)
        yield cfg["train"]["wandb_run_name"], cfg


def allocate(*, dry_run=False):
    prepare.allocate(list(grid()), dry_run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    allocate(dry_run=parser.parse_args().dry_run)
