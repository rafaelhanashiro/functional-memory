"""Qualify h_t(e^s) and softplus(s) h_t(e^s) at Q/K width 64: query sum-of-squares polynomials on z = e^s, each query's
learned mixture of exponentials sum_r c_r(x_t) e^(r s), with a degree-eight core at the recipe's rate.

Each run is its partner's recipe with z = e^s as the polynomial's input: h_t(e^s) from r41a4c74c5f58 (h_t(z) on
z = softplus(s), best 14.339) and softplus(s) h_t(e^s) from r41662adb22fa (softplus(s) h_t(s), 14.097), two recipes
that differ in their input and prefactor alone. Both take the square start (q1 = z, q2 = 0.01, so h = z^2 + 10^-4):
every query's kernel starts at e^(2s), or softplus(s) e^(2s), up to 10^-4, exponential attention at twice the score,
with every square factor's gradient nonzero (q2 = 0 is a saddle that would keep h a single square); the Taylor
start would give T_8(e^s), about exp(e^s). Every other initial array is the partner's, bit for bit. e^(8s) overflows
FP32 above s = 11, so both run the row-power shifted polynomial on its fused kernel, which needs head RMSNorm's max-abs
prescale; they train on a B300, B200 or H100, the GPUs that kernel is qualified on.
"""
from dataclasses import replace
from functools import partial
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

from experiments.transformer_pp import key_width_acceptance
from scaffolds.transformer.acceptance import attention_spec, comparison_recipe, main as run_acceptance
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.configs.base import validate_config

RUNS = Path(__file__).resolve().parent / "runs"
# Each run's partner by its prefactor: the run and its recipe's SHA256.
PARTNERS = {
    "none": ("r41a4c74c5f58", "851c389a0e00d5e595c5c02b30e09255249412fc3d4f9d11a5ba0551e70a7110"),
    "softplus": ("r41662adb22fa", "cdbb147dcb8b3b591a75590da398cfa3805880e770866471b45f6dadaa01599c"),
}
DEGREE = 8
# The settings that make a partner's recipe an exp-input one.
CHANGES = {"attention_score_transform": "exp", "attention_coefficient_initialization": "square",
           "attention_polynomial_shift": "row_power", "attention_backend": "fused",
           "attention_head_rms_prescale": "max_abs"}
GPU_TYPES = ("B300", "B200", "H100")
# The exp input's own modules beside the shifted kernel's (which shared acceptance selects): the width-64 kernel and
# models, the recipe rules, the square start and a training step's diagnostics.
TESTS = ("scaffolds/transformer/tests/test_shifted_polynomial_key_width.py",
         "scaffolds/transformer/tests/test_exp_input_sos.py")
EXECUTION_KEYS = ("workdir", "checkpoint_dir", "source_commit", "wandb_run_name", "wandb_group", "wandb_dir",
                  "wandb_mode")


def prefactor_of(config) -> str:
    model = config.model
    if (model.qk_head_dim, model.attention_degree, model.attention_score_transform) != (64, DEGREE, "exp"):
        raise ValueError(f"These runs are degree-{DEGREE} polynomials of z = e^s at Q/K width 64")
    if model.attention_score_prefactor not in PARTNERS:
        raise ValueError(f"The prefactors are {sorted(PARTNERS)}, not {model.attention_score_prefactor}")
    return model.attention_score_prefactor


def partner_config(prefactor):
    run, digest = PARTNERS[prefactor]
    path = RUNS / run / "config.yaml"
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Pinned partner {run} changed")
    return load_config(path)


def recipe(prefactor):
    partner = partner_config(prefactor)
    return replace(partner, model=replace(partner.model, **CHANGES))


def check_recipe(config):
    validate_config(config)
    prefactor = prefactor_of(config)
    actual, expected = comparison_recipe(config), comparison_recipe(recipe(prefactor))
    for entry in (actual, expected):
        for name in EXECUTION_KEYS:
            entry["train"].pop(name, None)
    if actual != expected:
        changed = sorted(f"{section}.{name}" for section in set(actual) | set(expected)
                         for name in set(actual.get(section, {})) | set(expected.get(section, {}))
                         if actual.get(section, {}).get(name) != expected.get(section, {}).get(name))
        raise ValueError(f"Settings differ from {PARTNERS[prefactor][0]}'s exp-input recipe: {changed}")
    if config.model.attention_head_rms_prescale != "max_abs":
        raise ValueError("The row-power shift evaluates head RMSNorm with the max-abs prescale")


def check_initialization(config):
    """Every array is the partner's, bit for bit, but the generator bias, which takes the square start."""
    from scaffolds.transformer.attention.nonnegative_polynomial import square_start

    check_recipe(config)
    prefactor = prefactor_of(config)
    actual = key_width_acceptance.flat_initial_parameters(config)
    original = key_width_acceptance.flat_initial_parameters(partner_config(prefactor))
    (bias,) = [path for path in actual if path.endswith("query_polynomial_bias")]
    if set(actual) != set(original) or any(actual[path].shape != original[path].shape
                                           or (path != bias and not np.array_equal(actual[path], original[path]))
                                           for path in actual):
        raise RuntimeError(f"Initial parameters differ from the partner {PARTNERS[prefactor][0]}'s")
    start = np.asarray(square_start(DEGREE), np.float32)
    if not np.array_equal(actual[bias], np.broadcast_to(start, actual[bias].shape)):
        raise RuntimeError("The generator bias does not take the square start")
    (amplitude,) = [path for path in actual if path.endswith("query_polynomial_amplitude")]
    if np.any(actual[amplitude] != 0):
        raise RuntimeError("The generator amplitude does not start at zero")
    return {"partner_run_id": PARTNERS[prefactor][0], "all_other_arrays_identical": True,
            "square_start": True, "generator_bias": start.tolist()}


def experiment_spec(config, *, entry_module):
    check_recipe(config)
    shared = attention_spec(config, entry_module=entry_module)
    return replace(shared, check_config=check_recipe, check_initialization=check_initialization,
                   required_backend="fused",
                   cpu_tests=(*shared.cpu_tests, *TESTS,
                              "experiments/transformer_pp/tests/test_exp_input_sos_acceptance.py"),
                   gpu_tests=(*shared.gpu_tests, *(test for test in TESTS if test not in shared.gpu_tests)))


def require_gpu_type(argv) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("config")
    parser.add_argument("--gpu-type", default="B300")
    parser.add_argument("--gpu-count", type=int, default=1)
    parser.add_argument("--runtime-env", action="store_true")
    args = parser.parse_known_args(argv)[0]
    if args.runtime_env:
        return
    if args.gpu_type.upper() not in GPU_TYPES:
        raise ValueError(f"These runs qualify and train on {', '.join(GPU_TYPES)} only, not {args.gpu_type}")
    if args.gpu_count != 1:
        raise ValueError(f"These runs train on one GPU, not {args.gpu_count}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    require_gpu_type(argv)
    run_acceptance(partial(experiment_spec, entry_module=__name__), argv)


if __name__ == "__main__":
    main()
