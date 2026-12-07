"""The exp-input SoS adapter: each run is its partner's recipe with z = e^s, the square start and the row-power shifted
fused kernel, and nothing else. Recipe checks only: no dataset or checkpoint is read."""
from dataclasses import replace

import pytest

from experiments.transformer_pp import exp_input_sos_acceptance as adapter
from scaffolds.transformer.configs import config_to_dict, load_config

STUDY = adapter.RUNS.parent
RUNS = {"r22ab7aede54d": "none", "r892c2eae1fcf": "softplus"}


def recipe(run):
    return load_config(STUDY / "runs" / run / "config.yaml")


@pytest.mark.parametrize("run", tuple(RUNS))
def test_each_run_is_its_partners_recipe_with_the_exp_input_alone(run):
    config = recipe(run)
    adapter.check_recipe(config)
    assert adapter.prefactor_of(config) == RUNS[run]
    actual, partner = config_to_dict(config), config_to_dict(adapter.partner_config(RUNS[run]))
    changed = {f"{section}.{key}" for section in actual for key in actual[section]
               if actual[section][key] != partner[section].get(key)}
    execution = {f"train.{key}" for key in adapter.EXECUTION_KEYS}
    assert changed - execution == {f"model.{key}" for key in adapter.CHANGES}


@pytest.mark.parametrize("run", tuple(RUNS))
def test_a_run_refuses_any_other_setting(run):
    config = recipe(run)
    for change, message in (({"attention_coefficient_initialization": "taylor"}, "Settings differ"),
                            ({"attention_degree": 12}, "degree-8"),
                            ({"attention_score_prefactor": "sigmoid"}, "prefactors"),
                            ({"attention_polynomial_shift": "none"}, "row-power")):
        with pytest.raises(ValueError, match=message):
            adapter.check_recipe(replace(config, model=replace(config.model, **change)))
    for section, change in (("optim", {"learning_rate": 2e-3}), ("train", {"seed": 0})):
        with pytest.raises(ValueError, match="Settings differ"):
            adapter.check_recipe(replace(config, **{section: replace(getattr(config, section), **change)}))


def test_the_runs_differ_in_their_prefactor_alone():
    none, softplus = (config_to_dict(recipe(run)) for run in RUNS)
    changed = {f"{section}.{key}" for section in none for key in none[section]
               if none[section][key] != softplus[section].get(key)}
    assert changed - {f"train.{key}" for key in adapter.EXECUTION_KEYS} == {"model.attention_score_prefactor"}


def test_the_runs_qualify_on_one_b300_b200_or_h100():
    config = str(STUDY / "runs" / "r22ab7aede54d" / "config.yaml")
    for gpu in adapter.GPU_TYPES:
        adapter.require_gpu_type([config, "--gpu-type", gpu])
    with pytest.raises(ValueError, match="only"):
        adapter.require_gpu_type([config, "--gpu-type", "A100"])
    with pytest.raises(ValueError, match="one GPU"):
        adapter.require_gpu_type([config, "--gpu-type", "B300", "--gpu-count", "2"])


@pytest.mark.parametrize("run", tuple(RUNS))
def test_each_run_selects_the_exp_input_and_shifted_kernel_tests(run):
    from scaffolds.transformer.acceptance import test_paths

    config = recipe(run)
    spec = adapter.experiment_spec(config, entry_module=adapter.__name__)
    assert spec.required_backend == "fused"
    for cpu in (True, False):
        paths = test_paths(spec, config_to_dict(config), resolved_backend="fused", cpu=cpu)
        assert set(adapter.TESTS) <= set(paths)
        # Shared acceptance's own module for the row-power shifted kernel, on both stages.
        assert any("test_shifted_polynomial_attention.py" in path for path in paths)
