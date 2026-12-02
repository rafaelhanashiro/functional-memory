"""Qualify first-token absolute weights against the signed static and query recipes."""
from dataclasses import replace
from functools import partial
from pathlib import Path

from scaffolds.transformer.acceptance import attention_spec, initialization_facts, main as shared_acceptance
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.configs.loader import config_to_dict


RUNS = Path(__file__).resolve().parent / "runs"
SIGNED_CONTROLS = {"static": "r6f55fe172f41", "query": "r1422e8000207"}


def check_recipe(config):
    control_id = SIGNED_CONTROLS.get(config.model.attention_coefficient_conditioning)
    if control_id is None:
        raise ValueError("Expected static or query-conditioned coefficients")
    expected = load_config(RUNS / control_id / "config.yaml")
    expected.model = replace(expected.model, attention_first_token_absolute=True,
                             attention_head_rms_prescale="max_abs")
    expected.train = replace(expected.train, workdir=config.train.workdir,
                             checkpoint_dir=config.train.checkpoint_dir, wandb_run_name=config.train.wandb_run_name,
                             source_commit=config.train.source_commit)
    if config_to_dict(config) != config_to_dict(expected):
        raise ValueError(f"First-token absolute-weight recipe differs from the matched signed control {control_id}")


def spec(config, *, entry_module):
    check_recipe(config)
    shared = attention_spec(config, entry_module=entry_module)
    return replace(shared, check_config=check_recipe, check_initialization=check_signed_initialization,
                   required_backend="mosaic",
                   cpu_tests=(*shared.cpu_tests, "experiments/transformer_pp/tests/test_first_token_absolute_acceptance.py",
                              "scaffolds/transformer/tests/test_query_gradient_dynamics.py"))


def check_signed_initialization(config):
    control_id = SIGNED_CONTROLS[config.model.attention_coefficient_conditioning]
    expected = initialization_facts(load_config(RUNS / control_id / "config.yaml"))
    actual = initialization_facts(config)
    if actual != expected:
        raise ValueError(f"Initial parameters differ from the signed control {control_id}")
    return {"signed_control": control_id, **actual}


if __name__ == "__main__":
    shared_acceptance(partial(spec, entry_module=__name__))
