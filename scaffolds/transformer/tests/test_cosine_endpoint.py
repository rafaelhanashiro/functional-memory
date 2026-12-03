from copy import deepcopy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.transformer.configs import Config, config_to_dict, validate_config
from scaffolds.transformer.configs.loader import config_dicts_equal
from scaffolds.transformer.training.optim import make_learning_rate_schedule


def test_shorter_decay_matches_original_schedule_and_then_holds_final_rate():
    cfg = Config()
    cfg.optim.warmup_steps = 100
    cfg.optim.total_steps = 2048
    counts = jnp.arange(2048)
    original = jax.vmap(make_learning_rate_schedule(cfg))(counts)
    cfg.optim.cosine_decay_steps = 2048
    cfg.optim.total_steps = 8192
    expected = np.full(8192, cfg.optim.min_learning_rate, dtype=np.float32)
    expected[:2048] = original
    np.testing.assert_allclose(jax.vmap(make_learning_rate_schedule(cfg))(jnp.arange(8192)),
                               expected, rtol=1e-6, atol=0)
    for invalid in (100, 8193, 2048.5):
        cfg.optim.cosine_decay_steps = invalid
        with pytest.raises(ValueError, match="cosine_decay_steps"):
            validate_config(cfg)


def test_schedule_option_preserves_legacy_config_equality():
    new = config_to_dict(Config())
    legacy = deepcopy(new)
    del legacy["optim"]["cosine_decay_steps"]
    assert config_dicts_equal(legacy, new)
    new["optim"]["cosine_decay_steps"] = 2048
    assert not config_dicts_equal(legacy, new)
