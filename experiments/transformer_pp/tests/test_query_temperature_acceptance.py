"""Query-dependent temperature at Q/K width 64: each run is its partner's recipe with QK RMSNorm's per-token query
scale, the two runs without the prefactor also starting their head scales at 2.

Committed files only: the partner recipes, the core runs without the prefactor and the allocated runs, plus the
repository's byte copies of the dataset manifests. The full-size initialization check runs on the GPU allocation;
here it runs on a small backbone built as the full one.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest

from experiments.transformer_pp import query_temperature_acceptance as adapter
from scaffolds.transformer.acceptance import matches_softmax_backbone_initialization, test_paths as selected_tests
from scaffolds.transformer.configs import config_to_dict, load_config

TESTS = "scaffolds/transformer/tests"
CORPUS = Path(__file__).resolve().parents[3] / "scaffolds/transformer/data/corpora/fineweb_12b"
# Each cell's (coefficient conditioning, parameterization, score transform, score prefactor).
FUNCTIONS = {
    "static_exp_sos": ("static", "sum_of_squares", "softplus", "exp"),
    "query_exp_sos": ("query", "sum_of_squares", "softplus", "exp"),
    "static_sos": ("static", "sum_of_squares", "softplus", "none"),
    "query_sos": ("query", "sum_of_squares", "softplus", "none"),
    "static_direct": ("static", "direct", "identity", "none"),
    "query_direct": ("query", "direct", "identity", "none"),
}
# The core runs without the prefactor, at the recipe's rate, of the cells that drop it.
CORE_RUNS = {"static_sos": "r54f771e54722", "query_sos": "r41a4c74c5f58"}
# Allocated run: (cell, label).
RUNS = {
    "r414a5cec9cef": ("static_exp_sos", "static-sos-m8-exp-prefactor-softplus-input-lr-double-query-temp"),
    "r863e2d890568": ("query_exp_sos", "query-sos-m8-exp-prefactor-softplus-input-w-decay-lr-double-query-temp"),
    "r22f47442a482": ("static_sos", "static-sos-m8-softplus-input-lr-double-head-scale-2-query-temp"),
    "r429be5b94855": ("query_sos", "query-sos-m8-softplus-input-w-decay-lr-double-head-scale-2-query-temp"),
    "r79751bcd40fb": ("static_direct", "static-m8-dk64-query-temp"),
    "rf9362e573e4f": ("query_direct", "query-m8-dk64-w-decay-query-temp"),
}


def changed(config, other):
    """Every differing setting, the evaluation's prescale included, but the execution keys."""
    first, second = config_to_dict(config), config_to_dict(other)
    for entry in (first, second):
        for key in adapter.EXECUTION_KEYS:
            entry["train"].pop(key, None)
    return {f"{section}.{name}" for section in set(first) | set(second)
            for name in set(first.get(section, {})) | set(second.get(section, {}))
            if first.get(section, {}).get(name) != second.get(section, {}).get(name)}


def small(config):
    return replace(config, model=replace(config.model, attention_backend="blocked", num_layers=2, hidden_size=64,
                                         num_heads=2, num_kv_heads=2, intermediate_size=128, vocab_size=64))


def with_model(config, **changes):
    return replace(config, model=replace(config.model, **changes))


@pytest.mark.parametrize("cell", tuple(adapter.CELLS))
def test_each_run_is_its_partner_with_the_per_token_query_scale(cell):
    run, rates, head_scale, changes = adapter.CELLS[cell]
    config, partner = adapter.recipe(cell), adapter.partner_config(run)
    assert adapter.match(config) == cell
    expected = {"model.qk_norm_token_scale", "model.qk_norm_token_scale_kernel_weight_decay",
                *(f"model.{name}" for name in changes)}
    if head_scale != partner.model.qk_norm_head_scale_initial:
        expected.add("model.qk_norm_head_scale_initial")
    if partner.model.attention_head_rms_prescale != "max_abs":
        expected.add("model.attention_head_rms_prescale")
    if partner.data.train_manifest != adapter.ORCD_MANIFESTS["train_manifest"]:
        expected |= {"data.train_manifest", "data.eval_manifest"}
    assert changed(config, partner) == expected
    model = config.model
    assert (model.attention_coefficient_conditioning, model.attention_coefficient_parameterization,
            model.attention_score_transform, model.attention_score_prefactor) == FUNCTIONS[cell]
    assert (model.attention_backend, model.qk_head_dim, model.attention_degree) == ("mosaic", 64, 8)
    assert (model.qk_norm, model.qk_norm_type, model.qk_norm_sharing, model.qk_norm_initial_scale,
            model.qk_norm_head_scale) == (True, "rms_norm", "per_layer", None, True)
    assert (model.qk_norm_token_scale, model.qk_norm_token_scale_kernel_weight_decay) == ("cosine", True)
    assert model.qk_norm_head_scale_initial == (2.0 if cell in CORE_RUNS else 1.0)
    assert (model.attention_output_scaling, model.attention_head_rms_prescale) == ("head_rms_norm", "max_abs")
    assert model.attention_coefficient_kernel_weight_decay is (model.attention_coefficient_conditioning == "query")
    assert (config.optim.learning_rate, config.optim.min_learning_rate) == rates == (
        partner.optim.learning_rate, partner.optim.min_learning_rate)
    assert rates == ((0.001, 0.0001) if cell.endswith("direct") else (0.002, 0.0002))
    assert (config.optim.warmup_steps, config.optim.total_steps, config.train.seed) == (455, 7570, 42)
    assert (config.data.train_manifest, config.data.eval_manifest) == tuple(adapter.ORCD_MANIFESTS.values())


@pytest.mark.parametrize("cell", tuple(CORE_RUNS))
def test_the_runs_without_the_prefactor_are_the_core_runs_at_twice_their_rate(cell):
    """Cells 3 and 4 equal the core runs h(z) and h_t(z) (Kennel, the recipe's rate) at twice their rate, with the
    head scales starting at 2, the per-token query scale, the max-abs prescale and ORCD's manifest copies."""
    core = load_config(adapter.RUNS / CORE_RUNS[cell] / "config.yaml")
    assert changed(adapter.recipe(cell), core) == {
        "optim.learning_rate", "optim.min_learning_rate", "model.qk_norm_head_scale_initial",
        "model.qk_norm_token_scale", "model.qk_norm_token_scale_kernel_weight_decay",
        "model.attention_head_rms_prescale", "data.train_manifest", "data.eval_manifest"}
    assert (2 * core.optim.learning_rate, 2 * core.optim.min_learning_rate) == adapter.TWICE_RATE


@pytest.mark.parametrize("section, name, value, message", (
        ("optim", "weight_decay", 0.5, "optim.weight_decay"),
        ("optim", "learning_rate", 0.004, "optim.learning_rate"),
        ("train", "seed", 43, "train.seed"),
        ("train", "eval_every", 100, "train.eval_every"),
        ("model", "qk_norm_token_scale_kernel_weight_decay", False, "model.qk_norm_token_scale_kernel_weight_decay"),
        ("model", "initialization", "transformer_reference", "model.initialization"),
        ("model", "attention_head_rms_prescale", "none", "max_abs prescale"),
        ("data", "train_manifest", "/data/cl/u/rafah/home/datasets/fineweb_12b/train/manifest.json",
         "data.train_manifest"),
))
@pytest.mark.parametrize("cell", tuple(adapter.CELLS))
def test_a_run_that_departs_from_its_cell_is_refused(cell, section, name, value, message):
    config = adapter.recipe(cell)
    config = replace(config, **{section: replace(getattr(config, section), **{name: value})})
    with pytest.raises(ValueError, match=message):
        adapter.check_recipe(config)


@pytest.mark.parametrize("cell, changes", (
        ("static_sos", {"qk_norm_head_scale_initial": 1.0}),
        ("query_exp_sos", {"qk_norm_head_scale_initial": 2.0}),
        ("query_sos", {"attention_score_prefactor": "exp"}),
        ("static_direct", {"qk_norm_token_scale": "none", "qk_norm_token_scale_kernel_weight_decay": False}),
))
def test_the_cells_are_exact(cell, changes):
    with pytest.raises(ValueError):
        adapter.check_recipe(with_model(adapter.recipe(cell), **changes))


@pytest.mark.parametrize("run", tuple(adapter.PARTNERS))
def test_the_partners_are_refused_without_the_token_scale(run):
    partner = adapter.partner_config(run)
    with pytest.raises(ValueError):
        adapter.check_recipe(partner)
    # With the prescale and ORCD's manifests as the runs take them, the token scale alone is missing.
    prepared = replace(with_model(partner, attention_head_rms_prescale="max_abs"),
                       data=replace(partner.data, **adapter.ORCD_MANIFESTS))
    with pytest.raises(ValueError, match="model.qk_norm_token_scale"):
        adapter.check_recipe(prepared)


@pytest.mark.parametrize("cell", tuple(adapter.CELLS))
def test_each_run_qualifies_its_kernels(cell):
    config = adapter.recipe(cell)
    spec = adapter.experiment_spec(config, entry_module=adapter.__name__)
    assert spec.required_backend == "mosaic"
    assert spec.check_config is adapter.check_recipe and spec.check_initialization is adapter.check_initialization
    recipe = config_to_dict(config)
    cpu = selected_tests(spec, recipe, resolved_backend="mosaic", cpu=True)
    gpu = selected_tests(spec, recipe, resolved_backend="mosaic", cpu=False)
    conditioning, parameterization, _, prefactor = FUNCTIONS[cell]
    query, sos = conditioning == "query", parameterization == "sum_of_squares"
    assert {adapter.ADAPTER_TESTS, f"{TESTS}/test_token_query_scale.py",
            f"{TESTS}/test_token_scale_weight_decay.py"} <= set(cpu)
    assert (f"{TESTS}/test_mosaic_query.py" in gpu) is query
    assert (f"{TESTS}/test_mosaic_unnormalized.py" in gpu) is not query
    assert (f"{TESTS}/test_mosaic_score_transform.py" in gpu) is sos
    assert (f"{TESTS}/test_mosaic_static_sos.py" in gpu) is (sos and not query)
    assert (f"{TESTS}/test_mosaic_softplus_sos.py" in gpu) is (sos and query)
    assert (f"{TESTS}/test_mosaic_score_prefactor.py" in gpu) is (prefactor == "exp")
    assert (f"{TESTS}/test_qk_head_scale_initial.py::test_gpu_qk_head_scale_initial" in gpu) is (cell in CORE_RUNS)
    assert len(cpu) == len(set(cpu)) and len(gpu) == len(set(gpu))


@pytest.mark.parametrize("cell", tuple(adapter.CELLS))
def test_initial_parameters_are_the_partners_with_the_token_scale_on_a_small_backbone(cell):
    run, _, head_scale, _ = adapter.CELLS[cell]
    config = small(adapter.recipe(cell))
    facts = adapter.compare_initial_parameters(config, small(adapter.partner_config(run)))
    assert facts["token_scale_parameters"] == 2 * 2 * (64 + 1)  # layers x heads x (w_h and a_h)
    assert facts["head_scale_initial"] == head_scale
    # The softmax backbone and every mechanism array at its declared start, w_h's draw included.
    assert set(matches_softmax_backbone_initialization(config)["mechanism_parameters"]) >= {
        "qk_norm_token_scale_kernel", "qk_norm_token_scale_amplitude", "qk_norm_head_log_scale"}


def test_the_initialization_check_refuses_other_draws_and_a_missing_token_scale():
    config, partner = small(adapter.recipe("static_direct")), small(adapter.partner_config("r9c69dd7cfc8d"))
    with pytest.raises(RuntimeError, match="differ from the partner"):
        adapter.compare_initial_parameters(replace(config, train=replace(config.train, seed=43)), partner)
    with pytest.raises(RuntimeError, match="must add exactly"):
        adapter.compare_initial_parameters(
            with_model(config, qk_norm_token_scale="none", qk_norm_token_scale_kernel_weight_decay=False), partner)


def test_the_manifests_must_be_byte_copies_of_the_partners():
    config = adapter.recipe("query_direct")
    train, evaluation = str(CORPUS / "train/manifest.json"), str(CORPUS / "eval/manifest.json")
    adapter.check_manifests(replace(config, data=replace(config.data, train_manifest=train, eval_manifest=evaluation)))
    with pytest.raises(RuntimeError, match="data.train_manifest"):
        adapter.check_manifests(replace(config, data=replace(config.data, train_manifest=evaluation,
                                                             eval_manifest=evaluation)))


@pytest.mark.parametrize("run", tuple(RUNS))
def test_the_allocated_runs_are_the_recipes(run):
    cell, label = RUNS[run]
    path = adapter.RUNS / run / "config.yaml"
    config = load_config(path)
    assert changed(config, adapter.recipe(cell)) == set()
    assert adapter.match(replace(config, train=replace(config.train, source_commit="0" * 40))) == cell
    record = json.loads((path.parent / "record.json").read_text())
    assert record["run_id"] == run and record["label"] == label == config.train.wandb_run_name
    assert record["config"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_runs_cover_every_cell_once():
    assert sorted(cell for cell, _ in RUNS.values()) == sorted(adapter.CELLS)


def test_query_temperature_runs_train_on_one_orcd_hopper_gpu():
    for gpu in adapter.GPU_TYPES:
        adapter.require_gpu_type(["recipe.yaml", "--gpu-type", gpu])
    adapter.require_gpu_type(["recipe.yaml"])
    for argv in (["--gpu-type", "B200"], ["--gpu-type", "B300"], ["--gpu-type", "H200", "--gpu-count", "2"]):
        with pytest.raises(ValueError, match="one H200 or H100"):
            adapter.require_gpu_type(["recipe.yaml", *argv])
    adapter.require_gpu_type(["recipe.yaml", "--gpu-type", "B300", "--runtime-env"])
