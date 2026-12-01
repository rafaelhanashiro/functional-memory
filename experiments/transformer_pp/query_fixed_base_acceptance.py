"""Degree-eight zero-initialized query residuals on two fixed score functions."""
from dataclasses import replace
from functools import partial
import hashlib
from pathlib import Path

import numpy as np

from scaffolds.transformer.acceptance import (
    attention_spec, comparison_recipe, main as run_acceptance, matches_softmax_backbone_initialization,
)
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.configs.base import validate_config

PARENT = Path(__file__).parent / "runs/r25fffc16c2f3/config.yaml"
PARENT_HASH = "ffa72e4d99f016bedfd07b7b858199734d71596b3af18a325813bd810e3620b2"
TEST = "scaffolds/transformer/tests/test_query_fixed_base.py"


def check_recipe(config):
    validate_config(config)
    if hashlib.sha256(PARENT.read_bytes()).hexdigest() != PARENT_HASH:
        raise ValueError("Query-model parent recipe changed")
    expected = comparison_recipe(load_config(PARENT))
    base = config.model.attention_query_fixed_base
    if base not in ("exp", "taylor", "exp_product") or config.model.attention_head_rms_prescale != "max_abs":
        raise ValueError("Expected a fixed exponential or Taylor base and max-abs head RMSNorm")
    expected["model"].update(attention_query_fixed_base=base, attention_coefficient_initialization="zero",
                             attention_coefficient_zero_constant=config.model.attention_coefficient_zero_constant)
    expected["train"]["gradient_event_capture"] = True
    expected["train"]["query_gradient_dynamics"] = config.train.query_gradient_dynamics
    actual = comparison_recipe(config)
    for section in ("model", "train", "optim", "data", "continuation"):
        for name in expected[section]:
            if section == "train" and name in ("workdir", "checkpoint_dir", "wandb_run_name", "source_commit"):
                continue
            if expected[section][name] != actual[section][name]:
                raise ValueError(f"Recipe mismatch at {section}.{name}")


def check_initialization(config):
    import jax
    from scaffolds.transformer.attention.parameters import (
        attention_parameter_specs, initial_attention_parameter_values, mechanism_key,
    )
    check_recipe(config)
    backbone = matches_softmax_backbone_initialization(config)
    params = initial_attention_parameter_values(
        attention_parameter_specs(config.model), num_layers=config.model.num_layers, num_heads=config.model.num_heads,
        key=mechanism_key(jax.random.PRNGKey(config.train.seed)))
    start = int(config.model.attention_coefficient_zero_constant)
    orders = list(range(start, 9))
    for name in ("query_polynomial_bias", "query_polynomial_amplitude"):
        arr = np.asarray(params[name])
        if arr.shape[-1] != len(orders) or np.any(arr):
            raise ValueError(f"Expected zero-initialized residual orders in {name}")
    # The fixed-constant generator selects orders 1..8 from the exact same full draw.
    full_model = replace(config.model, attention_coefficient_zero_constant=False)
    full = initial_attention_parameter_values(attention_parameter_specs(full_model),
        num_layers=full_model.num_layers, num_heads=full_model.num_heads,
        key=mechanism_key(jax.random.PRNGKey(config.train.seed)))
    np.testing.assert_array_equal(params["query_polynomial_kernel"], full["query_polynomial_kernel"][..., start:])
    if not np.any(np.asarray(params["query_polynomial_kernel"])):
        raise ValueError("Input projections must start active")
    return {**backbone, "fixed_base": config.model.attention_query_fixed_base,
            "residual_zero_at_initialization": True, "learned_orders": orders}


def check_probe(config, outcome, validation):
    from os import environ
    pilot = config.train.workdir / ".runtime" / "acceptance" / f"{environ['TRANSFORMER_GPU_TYPE']}-1" / "pilot"
    errors = []
    for step in (1, 2, 10):
        with np.load(pilot / f"query_dynamics_queries_{step:06d}.npz") as probe:
            error = float(probe["reconstruction_relative_error"])
            if not np.isfinite(error) or error > .05:
                raise ValueError(f"Native and reconstructed readout gradients differ at update {step}: {error}")
            if not np.isfinite(probe["weight_delta_abs"]).all() or not probe["pair_count"].sum():
                raise ValueError("Missing coefficient-only update or causal pairs")
            errors.append(error)
    return {"probe_steps": [1, 2, 10], "native_gradient_relative_errors": errors}


def experiment_spec(config, *, entry_module):
    check_recipe(config)
    shared = attention_spec(config, entry_module=entry_module)
    return replace(shared, check_config=check_recipe, check_initialization=check_initialization,
                   cpu_tests=(*shared.cpu_tests, TEST), gpu_tests=(*shared.gpu_tests, TEST),
                   check_pilot=check_probe if config.train.query_gradient_dynamics else None, required_backend="mosaic")


if __name__ == "__main__":
    run_acceptance(partial(experiment_spec, entry_module=__name__))
