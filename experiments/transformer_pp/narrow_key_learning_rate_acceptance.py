"""Qualify the learning-rate sweep at Q/K width 8: exp and z h_t(z), the degree-eight query SoS core on
z = softplus(s) under the input prefactor z, at two, four and six times the schedule's learning rate; the tanh query
polynomial of degree eight at two and four times; and z h_t(z) with a degree-sixteen core at four and six times.

Each run is its width-8 partner's recipe, from the key-width grid, with its peak and floor rates multiplied and head
RMSNorm's max-abs prescale, as every new run takes it: exp r2a45c9e3d452 (best 16.397), the query polynomial
r16b23893884d (16.854) and z h_t(z) r8d6683db38a8 (16.309). The degree-sixteen core is z h_t(z)'s recipe at total
degree seventeen on the row-power shifted fused kernel (the Mosaic kernels stop at degree twelve), as r2e7f5617fdf2's
is at Q/K width 4. Every run starts from its partner's parameters, bit for bit, but for the degree-sixteen core's
generator arrays, which take its degree and start at the Taylor factorization. Each kernel trains on the GPUs it is
qualified on at width 8 and takes its GPU cases (key_width_acceptance's, or the shifted kernel's width-8 module).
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
WIDTH = 8
# Each kernel: its partner run, the partner's recipe SHA256, the key-width partner whose GPU cases it takes (None for
# the shifted kernel, whose module shared acceptance selects), and its changes from the partner beside the rate.
KERNELS = {
    "exponential": ("r2a45c9e3d452", "5c38177c3ebeb16d2447e1515bd4794e894f83dcdc09eeed65e1c6d1a669c20b",
                    "exponential", {}),
    "query": ("r16b23893884d", "86c7df0a9f03354e46671838bb3f6432f49592ce1df1253c9ea1569caa0dfed7", "query", {}),
    "softplus_sos": ("r8d6683db38a8", "42b937f2b27924d094d838d93a6f9c41bcbc0bfb88c0f8b84783ecfcaaa71589",
                     "softplus_sos", {}),
    "softplus_sos_core16": ("r8d6683db38a8", "42b937f2b27924d094d838d93a6f9c41bcbc0bfb88c0f8b84783ecfcaaa71589", None,
                            {"attention_degree": 17, "attention_backend": "fused",
                             "attention_polynomial_shift": "row_power"}),
}
# Exp and z h_t(z) still improved from two to four times; six times brackets each one's best. At Q/K width 4 the
# degree-sixteen core is best at four times.
SCALES = {"exponential": (2.0, 4.0, 6.0), "query": (2.0, 4.0), "softplus_sos": (2.0, 4.0, 6.0),
          "softplus_sos_core16": (4.0, 6.0)}
# The query polynomial's Mosaic kernel at width 8 (key_width_acceptance.MOSAIC_QUERY_GPUS); the other partners
# qualify at every narrow width. The shifted fused kernel is qualified on a B200, and on a B300 by the run's own
# acceptance there (validation README, "Row-power shifted query polynomials"), as its degree-seventeen runs at Q/K
# width 4 trained.
GPU_TYPES = {"exponential": key_width_acceptance.gpu_types("exponential", WIDTH),
             "query": key_width_acceptance.MOSAIC_QUERY_GPUS[WIDTH],
             "softplus_sos": key_width_acceptance.gpu_types("softplus_sos", WIDTH),
             "softplus_sos_core16": ("B200", "B300")}
# The shifted kernel's cases at Q/K width 8 (shared acceptance selects its width-4 module for every shifted recipe).
SHIFTED_WIDTH_TESTS = ("scaffolds/transformer/tests/test_shifted_polynomial_key_width.py",)
# The query SoS core's generator arrays, which take its degree.
CORE_ARRAYS = ("query_polynomial_amplitude", "query_polynomial_bias", "query_polynomial_kernel")
RATES = ("learning_rate", "min_learning_rate")
PRESCALE = "max_abs"
EXECUTION_KEYS = ("workdir", "checkpoint_dir", "source_commit", "wandb_run_name",
                  "wandb_group", "wandb_dir", "wandb_mode")


def kernel_of(config) -> str:
    model = config.model
    if model.qk_head_dim != WIDTH:
        raise ValueError(f"This sweep trains at Q/K width {WIDTH}, not {model.qk_head_dim}")
    if model.attention_degree is None:
        return "exponential"
    if model.attention_coefficient_parameterization != "sum_of_squares":
        return "query"
    if model.attention_score_prefactor != "none":
        raise ValueError(f"No width-{WIDTH} partner takes the {model.attention_score_prefactor} prefactor")
    return "softplus_sos_core16" if model.attention_degree == 17 else "softplus_sos"


def partner_config(kernel):
    run, digest, _, _ = KERNELS[kernel]
    path = RUNS / run / "config.yaml"
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Pinned width-{WIDTH} partner {run} changed")
    return load_config(path)


def recipe(kernel, scale):
    if kernel not in KERNELS:
        raise ValueError(f"The kernels are {sorted(KERNELS)}, not {kernel!r}")
    if scale not in SCALES[kernel]:
        raise ValueError(f"The {kernel} learning-rate scales are {SCALES[kernel]}, not {scale}")
    partner = partner_config(kernel)
    model = replace(partner.model, attention_head_rms_prescale=PRESCALE, **KERNELS[kernel][3])
    return replace(partner, model=model,
                   optim=replace(partner.optim, **{name: getattr(partner.optim, name) * scale for name in RATES}))


def scale_of(config) -> float:
    kernel = kernel_of(config)
    ratio = config.optim.learning_rate / partner_config(kernel).optim.learning_rate
    for scale in SCALES[kernel]:
        if math.isclose(ratio, scale, rel_tol=1e-9):
            return scale
    raise ValueError(f"optim.learning_rate is {ratio:g} times its partner's; the scales are {SCALES[kernel]}")


def check_recipe(config):
    validate_config(config)
    kernel = kernel_of(config)
    actual, expected = comparison_recipe(config), comparison_recipe(recipe(kernel, scale_of(config)))
    for entry in (actual, expected):
        for name in EXECUTION_KEYS:
            entry["train"].pop(name, None)
    if actual != expected:
        changed = sorted(f"{section}.{name}" for section in set(actual) | set(expected)
                         for name in set(actual.get(section, {})) | set(expected.get(section, {}))
                         if actual.get(section, {}).get(name) != expected.get(section, {}).get(name))
        raise ValueError(f"Settings differ from {KERNELS[kernel][0]} at the scaled rate: {changed}")


def check_initialization(config):
    """Every partner array, bit for bit; a core of another degree's generator arrays take its degree and start at the
    Taylor factorization (amplitude 0, bias 1)."""
    check_recipe(config)
    kernel = kernel_of(config)
    actual = key_width_acceptance.flat_initial_parameters(config)
    original = key_width_acceptance.flat_initial_parameters(partner_config(kernel))
    resized = ({path for path in original if path.endswith(CORE_ARRAYS)}
               if "attention_degree" in KERNELS[kernel][3] else set())
    if set(actual) != set(original) or any(
            actual[path].shape != value.shape or not np.array_equal(actual[path], value)
            for path, value in original.items() if path not in resized):
        raise RuntimeError(f"Initial parameters differ from the partner {KERNELS[kernel][0]}'s")
    for path in resized:
        array, start = actual[path], {"amplitude": 0.0, "bias": 1.0}.get(path.rsplit("_", 1)[-1])
        if (array.shape[:-1] != original[path].shape[:-1] or array.shape[-1] != config.model.attention_degree
                or not np.all(np.isfinite(array)) or (start is not None and not np.all(array == start))):
            raise RuntimeError(f"The degree-{config.model.attention_degree} core's {path} is not its Taylor start")
    return {"partner_run_id": KERNELS[kernel][0], "all_partner_arrays_identical": True, "kernel": kernel,
            "core_arrays_at_taylor_start": sorted(resized)}


def experiment_spec(config, *, entry_module):
    check_recipe(config)
    kernel = kernel_of(config)
    shared = attention_spec(config, entry_module=entry_module)
    partner = KERNELS[kernel][2]
    own = key_width_acceptance.GPU_TESTS[partner] if partner else SHIFTED_WIDTH_TESTS
    return replace(shared, check_config=check_recipe, check_initialization=check_initialization,
                   required_backend=config.model.attention_backend,
                   gpu_tests=(*shared.gpu_tests, *(test for test in own if test not in shared.gpu_tests)),
                   cpu_tests=(*shared.cpu_tests, *(() if partner else SHIFTED_WIDTH_TESTS),
                              "experiments/transformer_pp/tests/test_narrow_key_learning_rate_acceptance.py"))


def require_gpu_type(argv) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("config")
    parser.add_argument("--gpu-type", default="B300")
    parser.add_argument("--runtime-env", action="store_true")
    args = parser.parse_known_args(argv)[0]
    if args.runtime_env:
        return
    allowed = GPU_TYPES[kernel_of(load_config(args.config))]
    if args.gpu_type.upper() not in allowed:
        raise ValueError(f"This run qualifies and trains on {' or '.join(allowed)} only, not {args.gpu_type}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    require_gpu_type(argv)
    run_acceptance(partial(experiment_spec, entry_module=__name__), argv)


if __name__ == "__main__":
    main()
