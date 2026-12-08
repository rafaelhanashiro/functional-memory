"""Plain scaled dot-product attention at Q/K width 64: each run is its QK-norm partner but for QK norm and the rate.

Committed files only: the partner recipes and the QK-norm runs at twice the rate. The initialization and manifest
checks run on the GPU allocation.
"""
import copy
from dataclasses import replace

import pytest

from experiments.transformer_pp import plain_qk_acceptance as adapter
from scaffolds.transformer.acceptance import test_paths as acceptance_test_paths

CASES = tuple((key, scale) for key in adapter.PARTNERS for scale in adapter.SCALES)
# Each allocated run: its partner key and rate scale.
RUNS = {"re79937fe4773": ("exponential", 1.0), "rb2291a64bd75": ("exponential", 2.0),
        "r31455b1aff9b": ("static", 1.0), "r5c251173cc80": ("static", 2.0),
        "r95245f5f58ce": ("query", 1.0), "rd177a4600b08": ("query", 2.0),
        "rb5bb8108531a": ("exp_prefactor_softplus_sos", 1.0), "re3780dce6dd6": ("exp_prefactor_softplus_sos", 2.0),
        "rd312f6714da3": ("exp_prefactor_softplus_sos_row_power", 1.0),
        "ra3d7d55fd30d": ("exp_prefactor_softplus_sos_row_power", 2.0)}


@pytest.mark.parametrize("key, scale", CASES)
def test_each_run_is_its_partner_without_qk_norm_at_one_or_two_times_its_rate(key, scale):
    config = adapter.recipe(key, scale)
    assert adapter.match(config) == (key, scale)
    partner = adapter.partner_config(key)
    assert (config.model.qk_norm, config.model.qk_norm_head_scale) == (False, False)
    assert (config.optim.learning_rate, config.optim.min_learning_rate) == (
        partner.optim.learning_rate * scale, partner.optim.min_learning_rate * scale)
    assert config.optim.learning_rate == {1.0: 0.001, 2.0: 0.002}[scale]
    assert config.model.initialization == partner.model.initialization == "transformer_truncated_reference"
    assert (config.optim.warmup_steps, config.optim.total_steps, config.train.seed) == (455, 7570, 42)
    assert config.data.train_manifest == adapter.ORCD_MANIFESTS["train_manifest"]
    assert config.model.attention_exp_shift == ("row_max" if key == "exponential" else partner.model.attention_exp_shift)
    shifted = key == "exp_prefactor_softplus_sos_row_power"
    assert (config.model.attention_backend, config.model.attention_polynomial_shift) == (
        ("fused", "row_power") if shifted else (partner.model.attention_backend, partner.model.attention_polynomial_shift))


@pytest.mark.parametrize("run", RUNS)
def test_each_allocated_run_is_its_recipe(run):
    from scaffolds.transformer.configs import load_config

    config = load_config(adapter.RUNS / run / "config.yaml")
    assert adapter.match(config) == RUNS[run]
    assert adapter._changed(adapter._compared(config), adapter._compared(adapter.recipe(*RUNS[run]))) == []


def test_every_cell_has_its_run():
    assert sorted(RUNS.values()) == sorted(CASES)


def test_the_row_power_runs_are_the_mosaic_runs_on_the_shifted_kernel():
    """The reruns of the e^s h_t(z) runs that overflowed: the same recipe but for the backend and the shift."""
    from scaffolds.transformer.configs import load_config

    for mosaic, shifted in (("rb5bb8108531a", "rd312f6714da3"), ("re3780dce6dd6", "ra3d7d55fd30d")):
        before, after = (adapter._compared(load_config(adapter.RUNS / run / "config.yaml")) for run in (mosaic, shifted))
        assert adapter._changed(after, before) == ["model.attention_backend", "model.attention_polynomial_shift"]


@pytest.mark.parametrize("key", tuple(adapter.TWICE_RATE_COMPARISONS))
def test_at_twice_the_rate_a_run_is_the_qk_norm_run_but_for_qk_norm(key):
    """The QK-norm runs at twice the rate were derived from the same partners: only the QK switches differ."""
    from scaffolds.transformer.configs import load_config

    comparison = load_config(adapter.RUNS / adapter.TWICE_RATE_COMPARISONS[key] / "config.yaml")
    plain = replace(comparison, model=replace(comparison.model, **adapter.PLAIN_QK))
    assert adapter._changed(adapter._compared(adapter.recipe(key, 2.0)), adapter._compared(plain)) == []


@pytest.mark.parametrize("change, message", (
        (("optim", "weight_decay", 0.5), "optim.weight_decay"),
        (("optim", "warmup_steps", 400), "optim.warmup_steps"),
        (("train", "eval_every", 100), "train.eval_every"),
        (("model", "initialization", "transformer_reference"), "model.initialization"),
        # The adapter's refusal, or for the row-power shift the configuration's, which needs the prescale.
        (("model", "attention_head_rms_prescale", "none"), "max.abs prescale"),
        (("data", "train_manifest", "/data/cl/u/rafah/home/datasets/fineweb_12b/train/manifest.json"),
         "data.train_manifest"),
))
@pytest.mark.parametrize("key", tuple(adapter.PARTNERS))
def test_a_run_that_departs_from_its_partner_is_refused(key, change, message):
    config = copy.deepcopy(adapter.recipe(key, 1.0))
    section, name, value = change
    with pytest.raises(ValueError, match=message):  # by the configuration itself or by the adapter
        setattr(config, section, replace(getattr(config, section), **{name: value}))
        adapter.check_recipe(config)


def test_qk_norm_rates_and_the_shift_are_pinned():
    with_qk = adapter.recipe("query", 1.0)
    with_qk.model = replace(with_qk.model, qk_norm=True, qk_norm_head_scale=True)
    with pytest.raises(ValueError, match="qk_norm"):
        adapter.check_recipe(with_qk)
    four = adapter.recipe("query", 1.0)
    four.optim = replace(four.optim, learning_rate=0.004, min_learning_rate=0.0004)
    with pytest.raises(ValueError, match="optim.learning_rate"):
        adapter.check_recipe(four)
    unshifted = adapter.recipe("exponential", 2.0)
    unshifted.model = replace(unshifted.model, attention_exp_shift="none")
    with pytest.raises(ValueError, match="model.attention_exp_shift"):
        adapter.check_recipe(unshifted)
    # e^s h_t(z) on the shifted kernel: the fused kernel alone, never the blocked reference nor Mosaic (which the
    # shift refuses).
    for backend in ("blocked", "mosaic"):
        moved = adapter.recipe("exp_prefactor_softplus_sos_row_power", 2.0)
        with pytest.raises(ValueError, match="attention_backend|attention_polynomial_shift"):
            moved.model = replace(moved.model, attention_backend=backend)
            adapter.check_recipe(moved)


@pytest.mark.parametrize("key", tuple(adapter.PARTNERS))
def test_each_run_qualifies_its_partners_kernel(key):
    config = adapter.recipe(key, 2.0)
    spec = adapter.experiment_spec(config, entry_module=adapter.__name__)
    assert spec.required_backend == adapter.PARTNERS[key][2]
    assert spec.check_initialization is adapter.check_initialization
    from scaffolds.transformer.configs import config_to_dict

    cpu = acceptance_test_paths(spec, config_to_dict(config), resolved_backend=spec.required_backend, cpu=True)
    gpu = acceptance_test_paths(spec, config_to_dict(config), resolved_backend=spec.required_backend, cpu=False)
    assert "experiments/transformer_pp/tests/test_plain_qk_acceptance.py" in cpu
    assert ("scaffolds/transformer/tests/test_unnormalized_fused_attention.py" in gpu) is (key == "exponential")
    assert ("scaffolds/transformer/tests/test_mosaic_score_prefactor.py" in gpu) is (key == "exp_prefactor_softplus_sos")
    shifted = key == "exp_prefactor_softplus_sos_row_power"
    assert (adapter.WIDTH_TESTS in gpu) is shifted and (adapter.WIDTH_TESTS in cpu) is shifted
    assert ("scaffolds/transformer/tests/test_shifted_polynomial_attention.py" in gpu) is shifted
    assert ("scaffolds/transformer/tests/test_score_prefactor.py" in cpu) is key.startswith("exp_prefactor")
    assert len(gpu) == len(set(gpu)) and len(cpu) == len(set(cpu))


def test_plain_qk_runs_train_on_one_h100():
    adapter.require_gpu_type(["recipe.yaml", "--gpu-type", "H100"])
    for argv in (["--gpu-type", "H200"], ["--gpu-type", "H100", "--gpu-count", "2"]):
        with pytest.raises(ValueError, match="one H100"):
            adapter.require_gpu_type(["recipe.yaml", *argv])
    adapter.require_gpu_type(["recipe.yaml", "--gpu-type", "B300", "--runtime-env"])
