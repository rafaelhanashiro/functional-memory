import pytest

from experiments.transformer_pp.polynomial_floor_dynamics_acceptance import ARMS, MATCHED, check_recipe, recipe


@pytest.mark.parametrize("form,init", ARMS)
def test_diagnostic_recipes_pin_model_data_optimizer_and_all_measurements(form, init):
    cfg = recipe(form, init)
    cfg.train.wandb_run_name = "new-run"
    check_recipe(cfg)
    assert cfg.model.attention_score_transform == "identity" and cfg.model.attention_score_prefactor == "none"
    assert cfg.train.gradient_event_capture and cfg.train.query_gradient_dynamics
    assert cfg.train.first_token_floor_diagnostics
    cfg.train.seed += 1
    with pytest.raises(ValueError, match="differs from"):
        check_recipe(cfg)


def test_same_initial_kernel_comparison_requires_a_supported_pair_and_max_abs_rms():
    with pytest.raises(ValueError, match="Unknown diagnostic arm"):
        recipe("single_square", "taylor")
    cfg = recipe("direct", MATCHED)
    cfg.model.attention_head_rms_prescale = "none"
    with pytest.raises(ValueError, match="differs from"):
        check_recipe(cfg)
