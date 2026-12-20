"""Recipe and resume compatibility for multiple coefficient updates per backbone update."""

import pytest

from scaffolds.transformer.configs import Config, ModelConfig, config_to_dict, load_config, save_config, validate_config
from scaffolds.transformer.configs.loader import config_dicts_equal


def _config(family="static"):
    config = Config()
    config.model = ModelConfig(
        attention_backend="blocked", attention_degree=8, attention_normalization=False,
        attention_coefficients="learned", attention_coefficient_sharing="per_head",
        attention_coefficient_conditioning="static" if family == "static" else "query",
        attention_coefficient_activation="identity" if family == "static" else "tanh",
        attention_coefficient_parameterization="sum_of_squares" if family == "sos" else "direct",
        attention_score_transform="softplus" if family == "sos" else "identity",
        attention_score_prefactor="exp" if family == "sos" else "none",
        attention_output_scaling="head_rms_norm",
    )
    config.data.batch_size = 16
    config.train.micro_batch_size = 2
    config.optim.coefficient_substeps = 4
    return config


@pytest.mark.parametrize("family", ["static", "query", "sos"])
@pytest.mark.parametrize("mode", ["split", "repeat"])
def test_substeps_round_trip(tmp_path, family, mode):
    config = _config(family)
    config.optim.coefficient_batch_mode = mode
    path = tmp_path / "config.yaml"
    save_config(config, path)
    assert load_config(path) == config


def test_legacy_resume_uses_one_step_and_detects_changed_updates():
    config = Config()
    legacy = config_to_dict(config)
    assert legacy["optim"].pop("coefficient_substeps") == 1
    assert legacy["optim"].pop("coefficient_batch_mode") == "split"
    assert config_dicts_equal(legacy, config_to_dict(config))
    config.optim.coefficient_substeps = 4
    split = config_to_dict(config)
    assert not config_dicts_equal(legacy, split)
    config.optim.coefficient_batch_mode = "repeat"
    assert not config_dicts_equal(split, config_to_dict(config))


@pytest.mark.parametrize("count, mode", [
    (True, "split"), (1.5, "split"), (0, "split"), (-1, "repeat"), (1, "repeat"), (4, "other"),
])
def test_reject_bad_substep_settings(count, mode):
    config = _config()
    config.optim.coefficient_substeps, config.optim.coefficient_batch_mode = count, mode
    with pytest.raises(ValueError, match="optim.coefficient_"):
        validate_config(config)


def test_only_split_requires_equal_microbatch_groups():
    config = _config()
    config.train.micro_batch_size = config.data.batch_size
    with pytest.raises(ValueError, match="divisible"):
        validate_config(config)
    config.optim.coefficient_batch_mode = "repeat"
    validate_config(config)


def test_reject_fixed_attention_and_conflicting_coefficient_policies():
    config = _config()
    config.model = ModelConfig()
    with pytest.raises(ValueError, match="optim.coefficient_substeps"):
        validate_config(config)
    config = _config()
    config.optim.coefficient_release_schedule, config.optim.coefficient_release_step = "all", 2
    with pytest.raises(ValueError, match="optim.coefficient_substeps"):
        validate_config(config)


def test_independent_rates_and_matched_decay_resume():
    config = _config("query")
    legacy = config_to_dict(config)
    legacy["optim"].pop("coefficient_substep_decay")
    legacy["optim"].pop("query_projection_learning_rate_scale")
    assert config_dicts_equal(legacy, config_to_dict(config))
    config.optim.coefficient_substep_decay = "per_backbone"
    assert not config_dicts_equal(legacy, config_to_dict(config))
    config.optim.query_coefficient_learning_rate_scale = 0.5
    config.optim.query_projection_learning_rate_scale = 0.125
    validate_config(config)
    config.optim.coefficient_substeps = 1
    with pytest.raises(ValueError, match="coefficient_substep_decay"):
        validate_config(config)


@pytest.mark.parametrize("policy,decay", [("bad", 0.1), ("per_backbone", 1000)])
def test_invalid_substep_decay(policy, decay):
    config = _config("query")
    config.optim.coefficient_substep_decay = policy
    config.optim.learning_rate = 0.001
    config.optim.weight_decay = decay
    with pytest.raises(ValueError, match="coefficient_substep_decay"):
        validate_config(config)
