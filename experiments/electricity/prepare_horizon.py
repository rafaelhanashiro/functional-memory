"""Prepare the paired, day-conditioned retrieval experiment."""
from dataclasses import replace
import itertools

from experiments.electricity import prepare
from scaffolds.transformer.configs import config_to_dict, validate_config

VARIANTS = ("exp_base", "exp_query", "exp_temp", "poly_base", "poly_query", "poly_coeff",
            "softmax_base", "softmax_query", "softmax_temp", "b1_base", "b1_query", "b1_coeff",
            "linear_query")
SEEDS = (11, 23, 37, 53, 71)
ORIGINAL = (4, 128)
LARGER = ((8, 256), (12, 384))


def recipe(variant, heads, seed, *, shape=ORIGINAL, degree=4):
    if variant not in VARIANTS or heads not in (1, 2, 4):
        raise ValueError("Unknown forecasting comparison")
    mechanism = "query" if variant.startswith("poly_") else variant.split("_")[0]
    if degree != 4 and not (mechanism == "query" and degree == 8):
        raise ValueError("Degree eight is an option for query polynomials")
    if shape not in (ORIGINAL, *LARGER):
        raise ValueError("Unknown forecasting shape")
    depth, width = shape
    # Preceding every-patch validation selected a shared peak rate for each shape.
    rate = .001 if shape == ORIGINAL else .0001
    cfg = prepare.neural(mechanism, "all", seed, rate, depth=depth, width=width, degree=degree)
    dim = cfg.model.hidden_size // heads
    cfg.model = replace(cfg.model, num_heads=heads, num_kv_heads=heads, qk_head_dim=dim, value_head_dim=dim)
    settings = cfg.data.dataset_config
    settings.update(horizon_variant=variant, forecast_mode="direct", forecast_days=4,
                    day_embedding_std=0.1, forecast_layer="last")
    label = "" if shape == ORIGINAL else f"l{depth}d{width}-"
    name = f"horizon-{label}{variant}"
    if degree == 8:
        family = "query" if variant == "poly_base" else variant
        name = f"degree8-l{depth}d{width}-{family}"
    cfg.train.wandb_run_name = f"electricity-{name}-direct-h{heads}-s{seed}-split-variance"
    validate_config(cfg)
    return cfg


def grid(*, scaled=False, variants=None, degree=4):
    shapes = LARGER if scaled else (ORIGINAL,)
    if variants is None:
        variants = VARIANTS if degree == 4 else ("poly_base", "poly_query", "poly_coeff")
    for seed, heads, variant, shape in itertools.product(SEEDS, (1, 4, 2), variants, shapes):
        cfg = recipe(variant, heads, seed, shape=shape, degree=degree)
        yield cfg.train.wandb_run_name, config_to_dict(cfg)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--scaled", action="store_true", help="Allocate the 8×256 and 12×384 grids only")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS)
    parser.add_argument("--degree", type=int, choices=(4, 8), default=4)
    options = parser.parse_args()
    prepare.allocate(list(grid(scaled=options.scaled, variants=options.variants, degree=options.degree)),
                     options.dry_run)
