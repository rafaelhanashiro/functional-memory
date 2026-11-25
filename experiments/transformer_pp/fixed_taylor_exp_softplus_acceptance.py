"""Qualify the fixed-Taylor ablation of the 2× LR query SoS control at key width 64."""
from dataclasses import fields, replace
from functools import partial
import hashlib
from pathlib import Path

from experiments.transformer_pp.shifted_polynomial_acceptance import EXECUTION_KEYS, partner_config
from scaffolds.transformer.acceptance import attention_spec, main as run_acceptance
from scaffolds.transformer.configs import config_to_dict, load_config, validate_config

CONTROL = Path(__file__).parent / "runs/r39d0469cc122/config.yaml"
CONTROL_SHA256 = "71a089a89c67d4157aaeab4ef8f6f0fe25c199e924cf5b95ab44cb64108c27ab"
TESTS = "experiments/transformer_pp/tests/test_fixed_taylor_exp_softplus.py"


def recipe():
    if hashlib.sha256(CONTROL.read_bytes()).hexdigest() != CONTROL_SHA256:
        raise ValueError("The pinned query SoS control recipe changed")
    control = load_config(CONTROL)
    fixed = partner_config("taylor")
    coefficient_settings = {field.name: getattr(fixed.model, field.name) for field in fields(fixed.model)
                            if field.name.startswith(("attention_coefficient", "attention_fixed_"))}
    model = replace(control.model, **coefficient_settings)
    data = replace(control.data, train_manifest=fixed.data.train_manifest, eval_manifest=fixed.data.eval_manifest)
    return replace(control, model=model, data=data)


def check_recipe(config):
    validate_config(config)
    actual, expected = config_to_dict(config), config_to_dict(recipe())
    for item in (actual, expected):
        for key in EXECUTION_KEYS:
            item["train"].pop(key, None)
    if actual != expected:
        raise ValueError("Expected the width-64 fixed Taylor m=8 recipe with softplus input, exp prefactor and 2× LR")


def experiment_spec(config, *, entry_module):
    check_recipe(config)
    shared = attention_spec(config, entry_module=entry_module)
    return replace(shared, check_config=check_recipe, required_backend="mosaic", cpu_tests=(*shared.cpu_tests, TESTS),
                   gpu_tests=(*shared.gpu_tests, TESTS))


if __name__ == "__main__":
    run_acceptance(partial(experiment_spec, entry_module=__name__))
