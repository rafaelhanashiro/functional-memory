import pytest

from experiments.transformer_pp.first_token_absolute_acceptance import RUNS, SIGNED_CONTROLS, check_recipe
from scaffolds.transformer.configs import load_config


@pytest.mark.parametrize("mode", ["static", "query"])
def test_only_first_token_rule_and_rms_arithmetic_change(mode):
    config = load_config(RUNS / SIGNED_CONTROLS[mode] / "config.yaml")
    config.train.source_commit = "a" * 40
    config.train.wandb_run_name = f"{mode}-first-token-abs"
    config.model.attention_head_rms_prescale = "max_abs"
    with pytest.raises(ValueError, match="matched signed control"):
        check_recipe(config)
    config.model.attention_first_token_absolute = True
    check_recipe(config)
    config.optim.warmup_steps -= 1
    with pytest.raises(ValueError, match="matched signed control"):
        check_recipe(config)
