"""Prepare the paired, day-conditioned retrieval experiment."""
from dataclasses import replace
import itertools

from experiments.electricity import horizon_ridge, prepare
from scaffolds.transformer.configs import config_to_dict, validate_config

VARIANTS = ("exp_base", "poly_base", "exp_query", "poly_query", "exp_temp", "poly_coeff")
B1_VARIANTS = ("b1_base", "b1_query", "b1_coeff")
SOFTMAX_VARIANTS = ("softmax_base", "softmax_query", "softmax_temp")
SUPPORTED = VARIANTS + B1_VARIANTS + SOFTMAX_VARIANTS + ("linear_query",)
SEEDS = (11, 23, 37, 53, 71)
ORIGINAL = (4, 128)
LARGER = ((8, 256), (12, 384))


def recipe(variant, heads, mode, seed, *, shape=ORIGINAL):
    if variant not in SUPPORTED or heads not in (1, 2, 4) or mode not in ("direct", "residual"):
        raise ValueError("Unknown forecasting comparison")
    if shape not in (ORIGINAL, *LARGER):
        raise ValueError("Unknown forecasting shape")
    depth, width = shape
    if variant == "linear_query":
        from experiments.electricity import linear

        cfg = linear.recipe("linear", heads, mode, seed, shape=shape)
    else:
        # Preceding every-patch validation selected a shared peak rate for each shape.
        rate = .001 if shape == ORIGINAL else .0001
        mechanism = "query" if variant.startswith("poly_") else variant.split("_")[0]
        cfg = prepare.neural(mechanism, "all", seed, rate, depth=depth, width=width, constant_feature=True)
        dim = cfg.model.hidden_size // heads
        cfg.model = replace(cfg.model, num_heads=heads, num_kv_heads=heads, qk_head_dim=dim, value_head_dim=dim)
    settings = cfg.data.dataset_config
    settings.update(horizon_variant=variant, forecast_mode=mode, forecast_days=4,
                    day_embedding_std=0.1, forecast_layer="last")
    if mode == "residual":
        settings["ridge"] = horizon_ridge.RECIPE.copy()
    label = "" if shape == ORIGINAL else f"l{depth}d{width}-"
    cfg.train.wandb_run_name = f"electricity-horizon-{label}{variant}-{mode}-h{heads}-s{seed}-split-variance"
    validate_config(cfg)
    return cfg


def grid(*, scaled=False):
    # Interleave the new shapes. Exercise both full day-conditioned models first.
    shapes = LARGER if scaled else (ORIGINAL,)
    modes = ("residual", "direct") if scaled else ("direct", "residual")
    variants = VARIANTS[-2:] + VARIANTS[:-2] if scaled else VARIANTS
    for seed, heads, mode, variant, shape in itertools.product(SEEDS, (1, 4, 2), modes, variants, shapes):
        cfg = recipe(variant, heads, mode, seed, shape=shape)
        yield cfg.train.wandb_run_name, config_to_dict(cfg)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--scaled", action="store_true", help="Allocate the 8×256 and 12×384 grids only")
    options = parser.parse_args()
    prepare.allocate(list(grid(scaled=options.scaled)), options.dry_run)
