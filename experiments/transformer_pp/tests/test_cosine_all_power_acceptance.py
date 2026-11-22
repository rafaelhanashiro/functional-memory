from dataclasses import replace

import numpy as np
import pytest

from experiments.transformer_pp import cosine_all_power_acceptance as adapter
from scaffolds.transformer.acceptance import test_paths as selected_test_paths
from scaffolds.transformer.configs import config_to_dict


@pytest.mark.parametrize("degree,backend", [(8, "mosaic"), (16, "fused")])
def test_pinned_cosine_recipe_and_backend_qualification(degree, backend):
    config = adapter.recipe(degree)
    assert config.model.attention_coefficient_orders == tuple(range(1, degree + 1))
    assert config.model.attention_coefficient_activation == "sigmoid"
    assert config.model.qk_norm_type == "rms_norm_cosine"
    spec = adapter.experiment_spec(config, entry_module=adapter.__name__)
    assert spec.required_backend == backend
    tests = selected_test_paths(spec, config_to_dict(config), resolved_backend=backend, cpu=False)
    assert f"{adapter.GPU_TEST_FILE}::test_cosine_all_power_kernel[{backend}-m{degree}]" in tests
    even_model = replace(config.model, attention_coefficient_orders=tuple(range(2, degree + 1, 2)))
    with pytest.raises(ValueError, match="attention_coefficient_orders"):
        adapter.check_recipe(replace(config, model=even_model))


@pytest.mark.parametrize("degree", [8, 16])
def test_pilot_checks_all_positive_orders_and_the_cosine_bound(degree):
    config = adapter.recipe(degree)
    gates = np.full((config.model.num_layers, config.model.num_heads, degree + 1), .5)
    gates[..., 0] = 0
    summary = {"min": gates.copy(), "max": gates.copy()}
    layers = [{"score_min": -.99, "score_max": 1.001} for _ in range(config.model.num_layers)]
    validation = {"attention_diagnostics": {"coefficients": {"effective_summary": summary}, "layers": layers}}
    assert adapter.check_pilot(config, {}, validation)["polynomial_orders"] == list(range(1, degree + 1))
    summary["max"][0, 0, 0] = .1
    with pytest.raises(RuntimeError, match="nonzero constant"):
        adapter.check_pilot(config, {}, validation)
    summary["max"][0, 0, 0] = 0
    summary["min"][..., 3] = summary["max"][..., 3] = 0
    with pytest.raises(RuntimeError, match="positive order"):
        adapter.check_pilot(config, {}, validation)
    summary["min"][..., 3] = summary["max"][..., 3] = .5
    layers[2]["score_min"] = np.nan
    with pytest.raises(RuntimeError, match="cosine scores"):
        adapter.check_pilot(config, {}, validation)
