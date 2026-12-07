"""Unit tests for the 2x-LR QK head-scale temperature-sweep acceptance adapter."""

from __future__ import annotations

from dataclasses import replace

import pytest

from experiments.transformer_pp import temperature_sweep_acceptance as adapter
from scaffolds.transformer.acceptance import (
    matches_softmax_backbone_initialization,
    test_paths as acceptance_test_paths,
)
from scaffolds.transformer.configs import config_to_dict


@pytest.mark.parametrize("variant", adapter.ALLOWED_VARIANTS)
def test_recipe_roundtrip_and_spec(variant):
    cfg = adapter.recipe(variant)
    assert adapter.variant_of(cfg) == variant
    adapter.check_recipe(cfg)
    spec = adapter.experiment_spec(cfg, entry_module=adapter.__name__)
    backend = cfg.model.attention_backend
    cpu = acceptance_test_paths(spec, config_to_dict(cfg), resolved_backend=backend, cpu=True)
    gpu = acceptance_test_paths(spec, config_to_dict(cfg), resolved_backend=backend, cpu=False)
    assert "scaffolds/transformer/tests/test_qk_head_scale_initial.py" in cpu
    assert "scaffolds/transformer/tests/test_qk_head_scale_initial.py::test_gpu_qk_head_scale_initial" in gpu
    assert "experiments/transformer_pp/tests/test_temperature_sweep_acceptance.py" in cpu
    if variant == "exp_token_scale_hs2":
        assert "scaffolds/transformer/tests/test_token_query_scale.py" in cpu
        assert "scaffolds/transformer/tests/test_token_scale_weight_decay.py" in cpu


@pytest.mark.parametrize("variant", adapter.ALLOWED_VARIANTS)
def test_rejects_unexpected_edits_and_plain_head_rms(variant):
    cfg = adapter.recipe(variant)
    with pytest.raises(ValueError, match="attention_head_rms_prescale"):
        adapter.check_recipe(replace(cfg, model=replace(cfg.model, attention_head_rms_prescale="none")))
    with pytest.raises(ValueError, match="optim.learning_rate"):
        adapter.check_recipe(replace(cfg, optim=replace(cfg.optim, learning_rate=0.001)))


@pytest.mark.parametrize("variant", adapter.ALLOWED_VARIANTS)
def test_matches_softmax_backbone_initialization_tiny(variant):
    cfg = adapter.recipe(variant)
    tiny = replace(
        cfg,
        model=replace(
            cfg.model,
            num_layers=2,
            hidden_size=128,
            num_heads=2,
            num_kv_heads=2,
            intermediate_size=256,
            max_seq_len=32,
            vocab_size=64,
            attention_backend="blocked",
            attention_blocked_implementation="scan",
        ),
    )
    facts = matches_softmax_backbone_initialization(tiny)
    assert "qk_norm_head_log_scale" in facts["mechanism_parameters"]
    if variant == "exp_token_scale_hs2":
        assert "qk_norm_token_scale_kernel" in facts["mechanism_parameters"]
        assert "qk_norm_token_scale_amplitude" in facts["mechanism_parameters"]
