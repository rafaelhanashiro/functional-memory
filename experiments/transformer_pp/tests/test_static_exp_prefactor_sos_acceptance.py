"""Static-coefficient e^s h(z) at Q/K width 64: each query e^s h_t(z) partner with the static relative-Taylor factors,
the max-abs prescale and its rate scaled."""
from dataclasses import replace
import hashlib
import json

import pytest

from experiments.transformer_pp import static_exp_prefactor_sos_acceptance as adapter
from scaffolds.transformer.acceptance import test_paths as selected_tests
from scaffolds.transformer.configs import config_to_dict, load_config, save_config

# run: (core degree, scale, label)
RUNS = {
    "ra27313ba785a": (8, 1.0, "static-sos-m8-exp-prefactor-softplus-input"),
    "r5373bdd75d07": (8, 2.0, "static-sos-m8-exp-prefactor-softplus-input-lr-double"),
    "r7d2dd27b3efb": (12, 1.0, "static-sos-m12-exp-prefactor-softplus-input"),
    "r78b0c2ad4a69": (12, 2.0, "static-sos-m12-exp-prefactor-softplus-input-lr-double"),
}
CORE_SCALES = tuple((degree, scale) for degree in adapter.PARTNERS for scale in adapter.SCALES)


def changed(config, other):
    first, second = config_to_dict(config), config_to_dict(other)
    for entry in (first, second):
        for key in adapter.EXECUTION_KEYS:
            entry["train"].pop(key, None)
    return {f"{section}.{name}" for section in set(first) | set(second)
            for name in set(first.get(section, {})) | set(second.get(section, {}))
            if first.get(section, {}).get(name) != second.get(section, {}).get(name)}


@pytest.mark.parametrize("degree, scale", CORE_SCALES)
def test_each_recipe_changes_the_static_settings_prescale_and_rate_alone(degree, scale):
    config, partner = adapter.recipe(degree, scale), adapter.partner_config(degree)
    expected = {f"model.{name}" for name in adapter.STATIC}
    expected |= {"optim.learning_rate", "optim.min_learning_rate"} if scale != 1.0 else set()
    if partner.model.attention_head_rms_prescale != adapter.PRESCALE:
        expected |= {"model.attention_head_rms_prescale"}
    assert changed(config, partner) == expected
    model = config.model
    assert (model.attention_coefficient_conditioning, model.attention_coefficient_parameterization) == (
        "static", "sum_of_squares")
    assert (model.attention_score_transform, model.attention_score_prefactor) == ("softplus", "exp")
    assert (model.attention_degree, model.attention_coefficient_input_power, model.qk_head_dim) == (degree, 0, 64)
    assert model.attention_backend == "mosaic" and model.mosaic_score_transform_problem() is None
    assert (adapter.core_degree(config), adapter.scale_of(config)) == (degree, scale)
    adapter.check_recipe(config)


@pytest.mark.parametrize("run", RUNS)
def test_the_allocated_runs_are_the_recipes(run):
    degree, scale, label = RUNS[run]
    path = adapter.RUNS / run / "config.yaml"
    config = load_config(path)
    assert changed(config, adapter.recipe(degree, scale)) == set()
    adapter.check_recipe(replace(config, train=replace(config.train, source_commit="0" * 40)))
    record = json.loads((path.parent / "record.json").read_text())
    assert record["run_id"] == run and record["label"] == label == config.train.wandb_run_name
    assert record["config"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_runs_cover_every_core_at_every_scale():
    assert sorted((degree, scale) for degree, scale, _ in RUNS.values()) == sorted(CORE_SCALES)


def test_other_recipes_are_refused():
    config = adapter.recipe(8, 2.0)
    for other in (adapter.partner_config(8),
                  replace(config, optim=replace(config.optim, learning_rate=3e-3)),
                  replace(config, train=replace(config.train, seed=43)),
                  replace(config, model=replace(config.model, attention_static_sos_parameterization="direct"))):
        with pytest.raises(ValueError):
            adapter.check_recipe(other)
    with pytest.raises(ValueError):
        adapter.recipe(8, 4.0)
    with pytest.raises(ValueError):
        adapter.core_degree(replace(config, model=replace(config.model, attention_degree=16)))


@pytest.mark.parametrize("degree", adapter.PARTNERS)
def test_the_spec_takes_mosaic_and_the_static_sos_cases(degree):
    config = adapter.recipe(degree, 1.0)
    spec = adapter.experiment_spec(config, entry_module=adapter.__name__)
    assert spec.required_backend == "mosaic"
    gpu = selected_tests(spec, config_to_dict(config), resolved_backend="mosaic", cpu=False)
    cpu = selected_tests(spec, config_to_dict(config), resolved_backend="mosaic", cpu=True)
    assert "scaffolds/transformer/tests/test_mosaic_static_sos.py" in gpu
    assert "scaffolds/transformer/tests/test_static_sos.py" in cpu
    assert "experiments/transformer_pp/tests/test_static_exp_prefactor_sos_acceptance.py" in spec.cpu_tests


def test_the_gpu_type_rule(tmp_path):
    path = tmp_path / "config.yaml"
    save_config(adapter.recipe(8, 1.0), path)
    for allowed in adapter.GPU_TYPES:
        adapter.require_gpu_type([str(path), "--gpu-type", allowed])
    with pytest.raises(ValueError):
        adapter.require_gpu_type([str(path), "--gpu-type", "B300"])
    adapter.require_gpu_type([str(path), "--gpu-type", "B300", "--runtime-env"])
