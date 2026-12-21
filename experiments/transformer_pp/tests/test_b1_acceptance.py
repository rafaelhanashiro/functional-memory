"""B1 run matrix, shared initialization checks and the post-update qualification."""
from dataclasses import replace

import numpy as np
import pytest

from experiments.transformer_pp import b1_acceptance as adapter
from scaffolds.transformer import acceptance
from scaffolds.transformer.configs import config_to_dict


@pytest.mark.parametrize("cell", adapter.CELLS)
def test_reference_schedule_and_device_checks(cell):
    mode, radius, learned, rate = cell
    config = adapter.recipe(*cell)
    config.train.wandb_run_name = "allocated"
    config.train.source_commit = "pinned"
    model, optim = config.model, config.optim
    assert (model.attention_b1, model.attention_b1_cutoff, model.attention_b1_learn_cutoff) == (mode, radius, learned)
    assert (model.num_layers, model.hidden_size, model.num_heads, model.qk_head_dim) == (15, 896, 14, 64)
    assert model.qk_norm_head_scale and model.attention_output_scaling == "none"
    assert model.attention_normalization == (mode == "gated_softmax")
    assert not config.train.gradient_event_capture and config.train.seed == 42
    assert (config.data.batch_size, config.train.micro_batch_size, config.data.sequence_length) == (256, 8, 2049)
    assert (optim.total_steps, optim.warmup_steps) == (7570, 455)
    assert (optim.learning_rate, optim.min_learning_rate) == (rate * 0.001, rate * 0.0001)
    spec = adapter.experiment_spec(config, entry_module=adapter.__name__)
    expected = "fused" if mode == "full" else "blocked"
    assert spec.required_backend == model.attention_backend == expected
    tests = ("scaffolds/transformer/tests/test_fused_b1.py",) if mode == "full" else adapter.GPU_TESTS
    for cpu, required in ((True, adapter.CPU_TESTS), (False, tests)):
        paths = acceptance.test_paths(spec, config_to_dict(config), resolved_backend=expected, cpu=cpu)
        assert set(required) <= set(paths)


@pytest.mark.parametrize("cell", [cell for cell in adapter.CELLS if cell[0] == "full"])
def test_full_b1_preserves_explicit_blocked_reference(cell):
    config = adapter.recipe(*cell, backend="blocked")
    spec = adapter.experiment_spec(config, entry_module=adapter.__name__)
    assert spec.required_backend == "blocked"
    assert replace(config.model, attention_backend="fused") == adapter.recipe(*cell).model
    paths = acceptance.test_paths(spec, config_to_dict(config), resolved_backend="blocked", cpu=False)
    assert "scaffolds/transformer/tests/test_fused_b1.py" not in paths
    assert set(adapter.GPU_TESTS) <= set(paths)


def test_only_the_six_requested_combinations_qualify():
    assert len(set(adapter.CELLS)) == 6
    for cell in [("gated_softmax", None, False, 2), ("degree8", 6., False, 2),
                 ("full", 8., True, 2), ("full", 8., False, 1)]:
        with pytest.raises(ValueError, match="Unsupported B1"):
            adapter.recipe(*cell)
    config = adapter.recipe("full", 6., True, 2)
    with pytest.raises(ValueError, match="min_learning_rate"):
        adapter.check_recipe(replace(config, optim=replace(config.optim, min_learning_rate=0.0001)))
    with pytest.raises(ValueError, match="seed"):
        adapter.check_recipe(replace(config, train=replace(config.train, seed=43)))


@pytest.mark.parametrize("cell", adapter.CELLS[:4])
def test_initialization_checks_the_backbone_and_projection_decay(cell):
    config = adapter.recipe(*cell)
    config.model = replace(config.model, num_layers=1, hidden_size=64, num_heads=1, num_kv_heads=1,
                           vocab_size=64, max_seq_len=16, intermediate_size=128)
    params = acceptance.matches_softmax_backbone_initialization(config)["mechanism_parameters"]
    assert {name for name, spec in params.items() if spec["weight_decay"]} == {"b1_kernel"}
    assert ("b1_cutoff_bias" in params) == cell[2]


@pytest.mark.parametrize("cell", adapter.CELLS)
def test_pilot_requires_finite_positive_radii_or_gates_and_learning_in_every_projection(cell):
    mode, radius, _, _ = cell
    channels = 2 if mode == "full" else 1
    config = adapter.recipe(*cell)
    norms = np.ones((15, 14, channels))
    stats = {"output_rms": np.ones((15, 14)), "kernel_l2": norms}
    if mode == "gated_softmax":
        positive = np.ones_like(norms)
        stats["effective_summary"] = {"min": positive}
    else:
        positive = np.full((15, 14), radius)
        stats["cutoff"] = positive
    validation = {"attention_diagnostics": {"coefficients": stats}}
    assert adapter.check_pilot(config, {}, validation)["max_kernel_l2_per_branch"] == [1.] * channels
    norms[..., -1] = 0
    with pytest.raises(RuntimeError, match="projection"):
        adapter.check_pilot(config, {}, validation)
    norms[..., -1] = 1
    positive[0, 0] = 0
    with pytest.raises(RuntimeError, match="gate|cutoff"):
        adapter.check_pilot(config, {}, validation)
