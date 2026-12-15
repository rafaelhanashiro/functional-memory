"""Prepare the paired, day-conditioned retrieval experiment."""
from dataclasses import replace
import itertools

from experiments.electricity import horizon_ridge, prepare
from scaffolds.transformer.configs import config_to_dict, validate_config

VARIANTS = ("exp_base", "poly_base", "exp_query", "poly_query", "exp_temp", "poly_coeff")
SEEDS = (11, 23, 37, 53, 71)


def recipe(variant, heads, mode, seed):
    if variant not in VARIANTS or heads not in (1, 2, 4) or mode not in ("direct", "residual"):
        raise ValueError("Unknown forecasting comparison")
    mechanism = "query" if variant.startswith("poly") else "exp"
    cfg = prepare.neural(mechanism, "all", seed, .001, constant_feature=True)
    dim = cfg.model.hidden_size // heads
    cfg.model = replace(cfg.model, num_heads=heads, num_kv_heads=heads, qk_head_dim=dim, value_head_dim=dim)
    settings = cfg.data.dataset_config
    settings.update(horizon_variant=variant, forecast_mode=mode, forecast_days=4,
                    day_embedding_std=0.1, forecast_layer="last")
    if mode == "residual":
        settings["ridge"] = horizon_ridge.RECIPE.copy()
    cfg.train.wandb_run_name = f"electricity-horizon-{variant}-{mode}-h{heads}-s{seed}"
    validate_config(cfg)
    return cfg


def grid():
    for args in itertools.product(SEEDS, (1, 4, 2), ("direct", "residual"), VARIANTS):
        seed, heads, mode, variant = args
        cfg = recipe(variant, heads, mode, seed)
        yield cfg.train.wandb_run_name, config_to_dict(cfg)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    prepare.allocate(list(grid()), options.dry_run)
