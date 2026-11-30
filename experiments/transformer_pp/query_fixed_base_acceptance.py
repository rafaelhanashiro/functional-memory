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
    if base not in ("exp", "taylor") or config.model.attention_head_rms_prescale != "max_abs":
        raise ValueError("Expected a fixed exponential or Taylor base and max-abs head RMSNorm")
    expected["model"].update(attention_query_fixed_base=base, attention_coefficient_initialization="zero",
                             attention_coefficient_zero_constant=True)
    expected["train"]["gradient_event_capture"] = True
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
    for name in ("query_polynomial_bias", "query_polynomial_amplitude"):
        arr = np.asarray(params[name])
        if arr.shape[-1] != 8 or np.any(arr):
            raise ValueError(f"Expected eight zero-initialized residual orders in {name}")
    if not np.any(np.asarray(params["query_polynomial_kernel"])):
        raise ValueError("Input projections must start active")
    return {**backbone, "fixed_base": config.model.attention_query_fixed_base,
            "residual_zero_at_initialization": True, "learned_orders": list(range(1, 9))}


def experiment_spec(config, *, entry_module):
    check_recipe(config)
    shared = attention_spec(config, entry_module=entry_module)
    return replace(shared, check_config=check_recipe, check_initialization=check_initialization,
                   cpu_tests=(*shared.cpu_tests, TEST), gpu_tests=(*shared.gpu_tests, TEST),
                   required_backend="mosaic")


if __name__ == "__main__":
    run_acceptance(partial(experiment_spec, entry_module=__name__))
