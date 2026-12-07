"""Unit checks for the six static polynomial diagnostic and control recipes."""

from dataclasses import replace

import pytest

from experiments.transformer_pp.static_poly_diagnostics_acceptance import (
    ALLOWED_VARIANTS,
    check_recipe,
    experiment_spec,
    recipe,
    variant_of,
)
from scaffolds.transformer.acceptance import (
    LOG_HINGE_TESTS,
    STATIC_POSITIVE_BASES_TESTS,
    test_paths as acceptance_test_paths,
)
from scaffolds.transformer.configs import config_to_dict


@pytest.mark.parametrize("variant", ALLOWED_VARIANTS)
def test_all_six_variants_validate_and_select_tests(variant):
    config = recipe(variant)
    assert variant_of(config) == variant
    check_recipe(config)
    spec = experiment_spec(config, entry_module="experiments.transformer_pp.static_poly_diagnostics_acceptance")
    resolved = config.model.attention_backend
    cpu_paths = acceptance_test_paths(spec, config_to_dict(config), resolved_backend=resolved, cpu=True)
    gpu_paths = acceptance_test_paths(spec, config_to_dict(config), resolved_backend=resolved, cpu=False)
    assert any("test_head_rms_prescale.py" in path for path in gpu_paths)
    if variant == "fixed_log_hinge_e2s":
        assert LOG_HINGE_TESTS in cpu_paths
        assert LOG_HINGE_TESTS in gpu_paths
    elif variant in ("exp_head_scale_2", "positive_taylor_mixture_m8", "bernstein_cosine_m8", "hermite_unit_sos_m12"):
        assert STATIC_POSITIVE_BASES_TESTS in cpu_paths
        assert any(path.startswith(f"{STATIC_POSITIVE_BASES_TESTS}::") for path in gpu_paths)
    if variant in ("bernstein_cosine_m8", "exp_cosine"):
        assert "scaffolds/transformer/tests/test_qk_rms_cosine.py" in cpu_paths


@pytest.mark.parametrize("variant", ALLOWED_VARIANTS)
def test_variants_reject_plain_head_rms_and_unexpected_edits(variant):
    config = recipe(variant)
    with pytest.raises(ValueError):
        check_recipe(replace(config, model=replace(config.model, attention_head_rms_prescale="none")))
    with pytest.raises(ValueError):
        check_recipe(replace(config, optim=replace(config.optim, weight_decay=0.5)))
