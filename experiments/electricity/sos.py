"""Allocate the paired Electricity comparison with query-dependent SoS factors."""
import argparse
from itertools import product

from experiments.electricity import prepare, prepare_horizon
from scaffolds.transformer.configs import config_to_dict, validate_config

SHAPES = (prepare_horizon.ORIGINAL, *prepare_horizon.LARGER)
VARIANTS = ("poly_coeff", "poly_query", "poly_base")
DEGREES = (4, 8)


def recipe(degree, variant, heads, seed, *, shape=prepare_horizon.ORIGINAL):
    """Keep the Electricity recipe and change only the score and its learned coefficients."""
    if degree not in DEGREES or variant not in VARIANTS:
        raise ValueError("Expected a degree-four or degree-eight query SoS model")
    cfg = prepare_horizon.recipe(variant, heads, seed, shape=shape)
    cfg.model = prepare.sos_model(cfg.model, degree)
    depth, width = shape
    cfg.train.wandb_run_name = f"electricity-sos{degree}-l{depth}d{width}-{variant}-direct-h{heads}-s{seed}-split-variance"
    validate_config(cfg)
    return cfg


def grid():
    """Rotate day conditioning across sizes and interleave the two degrees."""
    for seed, heads, day, degree, (j, shape) in product(
            prepare_horizon.SEEDS, (1, 4, 2), range(len(VARIANTS)), DEGREES, enumerate(SHAPES)):
        variant = VARIANTS[(day + j) % len(VARIANTS)]
        cfg = recipe(degree, variant, heads, seed, shape=shape)
        yield cfg.train.wandb_run_name, config_to_dict(cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--dry-run", action="store_true")
    flags.add_argument("--allocate", action="store_true")
    args = parser.parse_args()
    planned = list(grid())
    if len(planned) != 270:
        raise ValueError("Expected 270 direct forecasts")
    prepare.allocate(planned, args.dry_run)


if __name__ == "__main__":
    main()
