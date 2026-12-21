"""Allocate the paired Electricity comparison with query-dependent SoS factors."""
import argparse
from dataclasses import replace
from itertools import product

import yaml

from experiments.electricity import prepare, prepare_horizon
from scaffolds.transformer.configs import config_to_dict, validate_config

SHAPES = (prepare_horizon.ORIGINAL, *prepare_horizon.LARGER)
VARIANTS = ("poly_coeff", "poly_query", "poly_base")
DEGREES = (8, 4)
OFFSET = 2791


def recipe(degree, variant, heads, mode, seed, *, shape=prepare_horizon.ORIGINAL):
    """Keep the Electricity recipe and change only the score and its learned coefficients."""
    if degree not in DEGREES or variant not in VARIANTS:
        raise ValueError("Expected a degree-four or degree-eight query SoS model")
    cfg = prepare_horizon.recipe(variant, heads, mode, seed, shape=shape)
    # exp(s) [U(softplus(s))^2 + V(softplus(s))^2]. Taylor initialization is
    # applied to the factors themselves, without the direct kernel's r! scaling.
    cfg.model = replace(cfg.model, attention_degree=degree,
                        attention_score_transform="softplus", attention_score_prefactor="exp",
                        attention_coefficient_parameterization="sum_of_squares",
                        attention_coefficient_scale="none", attention_coefficient_amplitude_scale="none")
    depth, width = shape
    cfg.train.wandb_run_name = f"electricity-sos{degree}-l{depth}d{width}-{variant}-{mode}-h{heads}-s{seed}"
    validate_config(cfg)
    return cfg


def grid():
    """Rotate day conditioning across sizes and sample both degrees and modes early."""
    pairs = ((8, "residual"), (4, "direct"), (8, "direct"), (4, "residual"))
    for seed, heads, day, (degree, mode), (j, shape) in product(
            prepare_horizon.SEEDS, (1, 4, 2), range(len(VARIANTS)), pairs, enumerate(SHAPES)):
        variant = VARIANTS[(day + j) % len(VARIANTS)]
        cfg = recipe(degree, variant, heads, mode, seed, shape=shape)
        yield cfg.train.wandb_run_name, config_to_dict(cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--dry-run", action="store_true")
    flags.add_argument("--allocate", action="store_true")
    args = parser.parse_args()
    study = yaml.safe_load((prepare.STUDY / "sweep.yaml").read_bytes())
    if not args.dry_run and len(study["run_ids"]) != OFFSET:
        raise ValueError("Allocate once on the Electricity study through the degree-eight comparison")
    planned = list(grid())
    if len(planned) != 540:
        raise ValueError("Expected 540 paired forecasts")
    prepare.allocate(planned, args.dry_run)


if __name__ == "__main__":
    main()
