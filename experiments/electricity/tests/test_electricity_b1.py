"""Matched full B1 Electricity allocation, independent of control outcomes and local paths."""

from collections import Counter
from itertools import product

import pytest

from experiments.electricity import b1, prepare, prepare_horizon
from scaffolds.transformer.configs import config_to_dict


def target(cfg):
    return b1.Target(cfg.train.wandb_run_name, b1.recipe(config_to_dict(cfg)))


def test_b1_forecast_days_and_shared_controls():
    modern = [
        target(prepare_horizon.recipe(variant, heads, mode, seed, shape=shape))
        for shape, variant, heads, mode, seed in product(
            ((4, 128), (8, 256), (12, 384)), ("poly_base", "poly_query", "poly_coeff"),
            (1, 2, 4), ("direct", "residual"), (11, 23, 37, 53, 71))
    ]
    originals = [
        target(prepare.neural("query", "all", seed, rate, depth=depth, width=width, constant_feature=True))
        for (depth, width, rate), seed in product(((4, 128, .001), (8, 256, .0001), (12, 384, .0001)),
                                                 (11, 23, 37))
    ]
    runs = b1.distinct(modern + originals)
    assert runs == b1.distinct(originals + modern)
    assert len(runs) == len({t.label for t in runs}) == 273
    assert [t.keep for t in runs] == [True] * 8 + [False] * 265
    settings = [t.recipe["data"]["dataset_config"] for t in runs]
    assert Counter(s.get("horizon_variant") for s in settings) == {
        "b1_coeff": 90, "b1_query": 90, "b1_base": 90, None: 3,
    }
    assert all(s["ridge"]["scale"] == "train_sd" for s in settings if s.get("forecast_mode") == "residual")
    assert {t.recipe["model"]["qk_head_dim"] for t in runs} == {32, 64, 96, 128, 192, 256, 384}


def test_b1_preserves_earlier_ablations_and_rejects_drift():
    original = prepare.neural("query", "random", 41, .001, customers=8, customer_offset=192)
    original_fields = config_to_dict(original)
    cfg = b1.recipe(original_fields)
    assert cfg["data"] == original_fields["data"]
    assert cfg["optim"] == original_fields["optim"]
    assert cfg["train"]["seed"] == 41 and cfg["train"]["dtype"] == "float32"
    assert cfg["model"]["attention_b1"] == "full" and cfg["model"]["attention_backend"] == "fused"
    assert cfg["model"]["attention_b1_learn_cutoff"] and cfg["model"]["attention_b1_cutoff"] == 6
    assert not target(original).keep
    original_fields["optim"]["warmup_steps"] += 1
    with pytest.raises(ValueError, match="recipe changed"):
        b1.recipe(original_fields)
    original_fields["data"]["dataset_config"].pop("protocol")
    with pytest.raises(ValueError, match="split variance"):
        b1.recipe(original_fields)
