"""Qualify the two cosine-score query polynomials with a sigmoid coefficient at every positive order."""
from dataclasses import replace
from functools import partial
import hashlib
from pathlib import Path

import numpy as np

from scaffolds.transformer.acceptance import attention_spec, main as run_acceptance
from scaffolds.transformer.configs import config_to_dict, load_config, validate_config


CONTROL = Path(__file__).parent / "runs/rf1185ae8a89c/config.yaml"
CONTROL_SHA256 = "3f51fc1b16bd82d32377c238fc299b418530d09e924f969c485bdb80598639b5"
BACKENDS = {8: "mosaic", 16: "fused"}
EXECUTION_KEYS = ("workdir", "checkpoint_dir", "source_commit", "wandb_run_name",
                  "wandb_group", "wandb_dir", "wandb_mode")
GPU_TEST_FILE = "scaffolds/transformer/tests/test_cosine_all_power_kernels.py"


def recipe(degree):
    """Admit all positive powers in the matched width-four cosine recipe."""
    if degree not in BACKENDS:
        raise ValueError(f"Expected cosine polynomial degree 8 or 16, got {degree}")
    if hashlib.sha256(CONTROL.read_bytes()).hexdigest() != CONTROL_SHA256:
        raise ValueError("Pinned width-four cosine control rf1185ae8a89c changed")
    control = load_config(CONTROL)
    model = replace(control.model, attention_degree=degree, attention_backend=BACKENDS[degree],
                    attention_coefficient_orders=tuple(range(1, degree + 1)))
    return replace(control, model=model)


def check_recipe(config):
    validate_config(config)
    expected, actual = config_to_dict(recipe(config.model.attention_degree)), config_to_dict(config)
    for entry in (expected, actual):
        for key in EXECUTION_KEYS:
            entry["train"].pop(key, None)
    if actual != expected:
        changed = [f"{section}.{key}" for section in actual for key, value in actual[section].items()
                   if value != expected[section].get(key)]
        raise ValueError(f"Settings differ from the pinned all-power cosine recipe: {changed}")


def check_pilot(config, outcome, validation):
    diagnostic = validation["attention_diagnostics"]
    summary = diagnostic["coefficients"]["effective_summary"]
    low, high = (np.asarray(summary[key]) for key in ("min", "max"))
    degree = config.model.attention_degree
    shape = (config.model.num_layers, config.model.num_heads, degree + 1)
    if low.shape != shape or high.shape != shape:
        raise RuntimeError(f"Expected per-coordinate gate diagnostics of shape {shape}")
    if np.any(low[..., 0] != 0) or np.any(high[..., 0] != 0):
        raise RuntimeError("The polynomial has a nonzero constant")
    low, high = low[..., 1:], high[..., 1:]
    if not np.all((0 <= low) & (low <= high) & (high <= 1)):
        raise RuntimeError("Invalid sigmoid gate range")
    if np.any(high.max(axis=(0, 1)) == 0):
        raise RuntimeError("An entire positive order is inactive in the pilot")
    score_low = np.asarray([layer["score_min"] for layer in diagnostic["layers"]])
    score_high = np.asarray([layer["score_max"] for layer in diagnostic["layers"]])
    # Unit Q/K are rounded to BF16 before the contraction.
    if (score_low.size != config.model.num_layers
            or not np.all((-1.01 <= score_low) & (score_low <= score_high) & (score_high <= 1.01))):
        raise RuntimeError("Missing, nonfinite, or out-of-bounds per-layer cosine scores")
    return {"polynomial_orders": list(range(1, degree + 1)), "min_gate": float(low.min()),
            "max_gate": float(high.max()), "score_min": float(score_low.min()),
            "score_max": float(score_high.max())}


def experiment_spec(config, *, entry_module):
    check_recipe(config)
    shared = attention_spec(config, entry_module=entry_module)
    backend, degree = config.model.attention_backend, config.model.attention_degree
    gpu_test = f"{GPU_TEST_FILE}::test_cosine_all_power_kernel[{backend}-m{degree}]"
    return replace(shared, check_config=check_recipe, check_pilot=check_pilot,
                   cpu_tests=(*shared.cpu_tests, "scaffolds/transformer/tests/test_gated_even_coefficients.py",
                              "scaffolds/transformer/tests/test_qk_rms_cosine.py",
                              "experiments/transformer_pp/tests/test_cosine_all_power_acceptance.py"),
                   gpu_tests=(*shared.gpu_tests, gpu_test))


def main(argv=None):
    run_acceptance(partial(experiment_spec, entry_module=__name__), argv)


if __name__ == "__main__":
    main()
