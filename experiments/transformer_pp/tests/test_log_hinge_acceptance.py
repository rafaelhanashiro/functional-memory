"""Unit checks for the log-hinge Transformer++ acceptance adapter."""

from dataclasses import replace

import pytest

from experiments.transformer_pp.log_hinge_acceptance import check_recipe, experiment_spec, recipe
from scaffolds.transformer.acceptance import LOG_HINGE_TESTS, test_paths as acceptance_test_paths
from scaffolds.transformer.configs import config_to_dict


@pytest.mark.parametrize(
    "mode,beta_pos,lr",
    [("static", 1.0, 0.002), ("static", 2.0, 0.002), ("query", 2.0, 0.002), ("static", 2.0, 0.001)],
)
def test_log_hinge_recipes_and_acceptance_paths(mode, beta_pos, lr):
    config = recipe(mode, 1.0, beta_pos, 0.0, learning_rate=lr)
    check_recipe(config)
    spec = experiment_spec(config, entry_module="experiments.transformer_pp.log_hinge_acceptance")
    cpu_paths = acceptance_test_paths(spec, config_to_dict(config), resolved_backend="fused", cpu=True)
    gpu_paths = acceptance_test_paths(spec, config_to_dict(config), resolved_backend="fused", cpu=False)
    assert LOG_HINGE_TESTS in cpu_paths
    assert LOG_HINGE_TESTS in gpu_paths
    assert any("test_head_rms_prescale.py::" in p for p in gpu_paths)


def test_log_hinge_adapter_refuses_plain_head_rms_and_unexpected_changes():
    config = recipe("static", 1.0, 2.0, 0.0)
    with pytest.raises(ValueError):
        check_recipe(replace(config, model=replace(config.model, attention_head_rms_prescale="none")))
    with pytest.raises(ValueError):
        check_recipe(replace(config, optim=replace(config.optim, weight_decay=0.5)))
