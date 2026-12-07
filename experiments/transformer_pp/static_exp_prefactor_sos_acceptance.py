"""Qualify e^s h(z) with static SoS coefficients at Q/K width 64: exp of the raw score times one learned sum of squares
h(z) per head, z = softplus(s), the same for every query.

Each run is a query e^s h_t(z) recipe, the degree-eight core raeaa47865867 (best 14.067) or the degree-twelve core
r99fe75016666 (14.086), with the static relative-Taylor factors in place of the query generator (the six settings that
separate static from query z h(z), ra3bffee9a528 from r841f35a24241) and head RMSNorm's max-abs prescale, at the
recipe's rate and double. The static factors start at the Taylor factorization, where the query generator's
amplitude is zero, so every run starts as its partner's function, and every other initial array is the partner's,
bit for bit. The Mosaic exp-prefactor kernel evaluates them as every query's equal coefficients, on an H100 or B200.
"""
from dataclasses import replace
from functools import partial
import argparse
import hashlib
import math
from pathlib import Path
import sys

import numpy as np

from experiments.transformer_pp import key_width_acceptance
from scaffolds.transformer.acceptance import attention_spec, comparison_recipe, main as run_acceptance
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.configs.base import validate_config

RUNS = Path(__file__).resolve().parent / "runs"
# Each core degree's query partner: its run and recipe SHA256.
PARTNERS = {
    8: ("raeaa47865867", "6225bc0496c3da72aa51b4be41540cd0f88219f1622364dad16b972058102a9c"),
    12: ("r99fe75016666", "0cb40dd62ea706d3efa6dff8750382ea27b36dda97605eb2820927b3cdba6225"),
}
# The settings that separate static from query SoS (ra3bffee9a528 from r841f35a24241).
STATIC = {"attention_coefficient_conditioning": "static", "attention_coefficient_activation": "identity",
          "attention_static_sos_parameterization": "relative_taylor", "attention_coefficient_amplitude_initial": 1.0,
          "attention_coefficient_projection_initial_std": 0.0, "attention_coefficient_kernel_weight_decay": False}
SCALES = (1.0, 2.0)
RATES = ("learning_rate", "min_learning_rate")
PRESCALE = "max_abs"
# The Mosaic exp-prefactor kernels' qualified GPUs (attention/pieces.py mosaic_score_transform_problem), where
# test_mosaic_static_sos.py runs.
GPU_TYPES = ("H100", "B200")
QUERY_ARRAYS = ("query_polynomial_amplitude", "query_polynomial_bias", "query_polynomial_kernel")
STATIC_ARRAY = "polynomial_square_factors"
EXECUTION_KEYS = ("workdir", "checkpoint_dir", "source_commit", "wandb_run_name",
                  "wandb_group", "wandb_dir", "wandb_mode")


def core_degree(config) -> int:
    model = config.model
    if (model.qk_head_dim, model.attention_score_prefactor, model.attention_coefficient_input_power) != (64, "exp", 0):
        raise ValueError("These runs are e^s h(z) at Q/K width 64, without an input power")
    if model.attention_degree not in PARTNERS:
        raise ValueError(f"The core degrees are {sorted(PARTNERS)}, not {model.attention_degree}")
    return model.attention_degree


def partner_config(degree):
    run, digest = PARTNERS[degree]
    path = RUNS / run / "config.yaml"
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Pinned query partner {run} changed")
    return load_config(path)


def recipe(degree, scale):
    if scale not in SCALES:
        raise ValueError(f"The learning-rate scales are {SCALES}, not {scale}")
    partner = partner_config(degree)
    model = replace(partner.model, attention_head_rms_prescale=PRESCALE, **STATIC)
    return replace(partner, model=model,
                   optim=replace(partner.optim, **{name: getattr(partner.optim, name) * scale for name in RATES}))


def scale_of(config) -> float:
    ratio = config.optim.learning_rate / partner_config(core_degree(config)).optim.learning_rate
    for scale in SCALES:
        if math.isclose(ratio, scale, rel_tol=1e-9):
            return scale
    raise ValueError(f"optim.learning_rate is {ratio:g} times its partner's; the scales are {SCALES}")


def check_recipe(config):
    validate_config(config)
    degree = core_degree(config)
    actual, expected = comparison_recipe(config), comparison_recipe(recipe(degree, scale_of(config)))
    for entry in (actual, expected):
        for name in EXECUTION_KEYS:
            entry["train"].pop(name, None)
    if actual != expected:
        changed = sorted(f"{section}.{name}" for section in set(actual) | set(expected)
                         for name in set(actual.get(section, {})) | set(expected.get(section, {}))
                         if actual.get(section, {}).get(name) != expected.get(section, {}).get(name))
        raise ValueError(f"Settings differ from {PARTNERS[degree][0]}'s static recipe: {changed}")


def check_initialization(config):
    """Every array the static and query models share is the partner's, bit for bit; the static factors, in place of
    the query generator's arrays, start at the Taylor factorization (relative-Taylor b = 1)."""
    check_recipe(config)
    degree = core_degree(config)
    actual = key_width_acceptance.flat_initial_parameters(config)
    original = key_width_acceptance.flat_initial_parameters(partner_config(degree))
    shared = set(actual) & set(original)
    if (set(actual) - shared != {STATIC_ARRAY} or set(original) - shared != set(QUERY_ARRAYS)
            or any(actual[path].shape != original[path].shape or not np.array_equal(actual[path], original[path])
                   for path in shared)):
        raise RuntimeError(f"Initial parameters differ from the partner {PARTNERS[degree][0]}'s")
    factors = actual[STATIC_ARRAY]
    if factors.shape[-1] != degree + 1 or not np.all(factors == 1.0):
        raise RuntimeError("The static factors do not start at the Taylor factorization")
    return {"partner_run_id": PARTNERS[degree][0], "all_shared_arrays_identical": True,
            "static_factors_at_taylor_start": True}


def experiment_spec(config, *, entry_module):
    check_recipe(config)
    shared = attention_spec(config, entry_module=entry_module)
    return replace(shared, check_config=check_recipe, check_initialization=check_initialization,
                   required_backend="mosaic",
                   cpu_tests=(*shared.cpu_tests,
                              "experiments/transformer_pp/tests/test_static_exp_prefactor_sos_acceptance.py"))


def require_gpu_type(argv) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("config")
    parser.add_argument("--gpu-type", default="B200")
    parser.add_argument("--runtime-env", action="store_true")
    args = parser.parse_known_args(argv)[0]
    if args.runtime_env:
        return
    if args.gpu_type.upper() not in GPU_TYPES:
        raise ValueError(f"These runs qualify and train on {' or '.join(GPU_TYPES)} only, not {args.gpu_type}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    require_gpu_type(argv)
    run_acceptance(partial(experiment_spec, entry_module=__name__), argv)


if __name__ == "__main__":
    main()
