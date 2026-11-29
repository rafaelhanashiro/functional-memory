"""The learning-rate sweep at Q/K width 8: each kernel's width-8 partner with the rate scaled and the max-abs
prescale, and e^s h_t(z) as z h_t(z) with exp of the raw score in place of the factor z on the shifted fused kernel."""
from dataclasses import replace
import hashlib
import json

import pytest

from experiments.transformer_pp import narrow_key_learning_rate_acceptance as adapter
from scaffolds.transformer.acceptance import test_paths as selected_tests
from scaffolds.transformer.configs import config_to_dict, load_config

SOS = "query-sos-core-m8-softplus-times-input-total-m9-rope-w-decay-dk8"
EXP_SOS = "query-sos-m8-exp-prefactor-softplus-input-row-power-shift-w-decay-dk8"
# run: (kernel, scale, label)
RUNS = {
    "r6cea37aad81e": ("exponential", 2.0, "exp-head-scale-row-max-dk8-lr-double"),
    "rfd92f4be46ec": ("exponential", 4.0, "exp-head-scale-row-max-dk8-lr-quadruple"),
    "r1cd3b7e43ef2": ("softplus_sos", 2.0, f"{SOS}-lr-double"),
    "r2b15a152d0d6": ("softplus_sos", 4.0, f"{SOS}-lr-quadruple"),
    "re276eca43961": ("exponential", 6.0, "exp-head-scale-row-max-dk8-lr-sextuple"),
    "r5f604687cef1": ("softplus_sos", 6.0, f"{SOS}-lr-sextuple"),
    "r388a5cd1744d": ("exp_prefactor_softplus_sos", 1.0, EXP_SOS),
    "r2986a0d85ea5": ("exp_prefactor_softplus_sos", 2.0, f"{EXP_SOS}-lr-double"),
    "ra25371a46296": ("exp_prefactor_softplus_sos", 4.0, f"{EXP_SOS}-lr-quadruple"),
    "r9d99690af357": ("query", 2.0, "query-m8-dk8-w-decay-lr-double"),
    "rbc9944155b5b": ("query", 4.0, "query-m8-dk8-w-decay-lr-quadruple"),
}
KERNEL_SCALES = tuple((kernel, scale) for kernel in adapter.KERNELS for scale in adapter.SCALES[kernel])


def changed(config, other):
    first, second = config_to_dict(config), config_to_dict(other)
    for entry in (first, second):
        for key in adapter.EXECUTION_KEYS:
            entry["train"].pop(key, None)
    return {f"{section}.{name}" for section in set(first) | set(second)
            for name in set(first.get(section, {})) | set(second.get(section, {}))
            if first.get(section, {}).get(name) != second.get(section, {}).get(name)}


@pytest.mark.parametrize("kernel, scale", KERNEL_SCALES)
def test_each_recipe_changes_the_rate_prescale_and_kernel_changes_alone(kernel, scale):
    config, partner = adapter.recipe(kernel, scale), adapter.partner_config(kernel)
    rates = {"optim.learning_rate", "optim.min_learning_rate"} if scale != 1.0 else set()
    expected = rates | {f"model.{name}" for name in adapter.KERNELS[kernel][3]}
    if partner.model.attention_head_rms_prescale != adapter.PRESCALE:
        expected |= {"model.attention_head_rms_prescale"}
    assert changed(config, partner) == expected
    assert config.model.qk_head_dim == 8 and config.model.attention_head_rms_prescale == "max_abs"
    assert config.optim.learning_rate == pytest.approx(scale * 1e-3, rel=1e-12)
    assert config.optim.min_learning_rate == pytest.approx(scale * 1e-4, rel=1e-12)
    assert (adapter.kernel_of(config), adapter.scale_of(config)) == (kernel, scale)
    adapter.check_recipe(config)


def test_exp_prefactor_core_is_z_h_t_z_with_exp_of_the_raw_score_on_the_shifted_kernel():
    model = adapter.recipe("exp_prefactor_softplus_sos", 1.0).model
    assert (model.attention_score_transform, model.attention_score_prefactor) == ("softplus", "exp")
    assert (model.attention_degree, model.attention_coefficient_input_power) == (8, 0)
    assert model.attention_coefficient_parameterization == "sum_of_squares"
    assert (model.attention_backend, model.attention_polynomial_shift) == ("fused", "row_power")


@pytest.mark.parametrize("run", RUNS)
def test_the_allocated_runs_are_the_recipes(run):
    kernel, scale, label = RUNS[run]
    path = adapter.RUNS / run / "config.yaml"
    config = load_config(path)
    assert changed(config, adapter.recipe(kernel, scale)) == set()
    adapter.check_recipe(replace(config, train=replace(config.train, source_commit="0" * 40)))
    record = json.loads((path.parent / "record.json").read_text())
    assert record["run_id"] == run and record["label"] == label == config.train.wandb_run_name
    assert record["config"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_runs_cover_every_kernel_at_every_scale():
    assert sorted((kernel, scale) for kernel, scale, _ in RUNS.values()) == sorted(KERNEL_SCALES)


def test_other_recipes_are_refused():
    config = adapter.recipe("softplus_sos", 2.0)
    # The partner itself, another rate or seed or setting, and the unshifted e^s h_t(z) on the Mosaic kernel.
    for other in (adapter.partner_config("softplus_sos"),
                  replace(config, optim=replace(config.optim, learning_rate=3e-3)),
                  replace(config, train=replace(config.train, seed=43)),
                  replace(config, model=replace(config.model, qk_norm_eps=2 * config.model.qk_norm_eps)),
                  replace(config, model=replace(config.model, attention_score_prefactor="exp",
                                                attention_coefficient_input_power=0, attention_degree=8))):
        with pytest.raises(ValueError):
            adapter.check_recipe(other)
    for kernel, scale in (("exponential", 1.0), ("query", 6.0), ("softplus_sos", 8.0),
                          ("exp_prefactor_softplus_sos", 6.0)):
        with pytest.raises(ValueError):
            adapter.recipe(kernel, scale)


@pytest.mark.parametrize("kernel", adapter.KERNELS)
def test_the_spec_takes_the_partners_backend_and_gpu_cases(kernel):
    config = adapter.recipe(kernel, 2.0)
    spec = adapter.experiment_spec(config, entry_module=adapter.__name__)
    assert spec.required_backend == config.model.attention_backend
    gpu = selected_tests(spec, config_to_dict(config), resolved_backend=spec.required_backend, cpu=False)
    partner = adapter.KERNELS[kernel][2]
    for test in (adapter.key_width_acceptance.GPU_TESTS[partner] if partner
                 else ("scaffolds/transformer/tests/test_shifted_polynomial_attention.py",)):
        assert test in gpu
    assert "experiments/transformer_pp/tests/test_narrow_key_learning_rate_acceptance.py" in spec.cpu_tests


def test_the_gpu_type_rule(tmp_path):
    from scaffolds.transformer.configs import save_config
    for kernel, allowed, refused in (("exponential", "B300", "B200"), ("softplus_sos", "B200", "B300"),
                                     ("softplus_sos", "H100", "B300"), ("query", "B300", "B200"),
                                     ("exp_prefactor_softplus_sos", "B300", "A100")):
        path = tmp_path / f"{kernel}.yaml"
        save_config(adapter.recipe(kernel, 2.0), path)
        adapter.require_gpu_type([str(path), "--gpu-type", allowed])
        with pytest.raises(ValueError):
            adapter.require_gpu_type([str(path), "--gpu-type", refused])
        adapter.require_gpu_type([str(path), "--gpu-type", refused, "--runtime-env"])
