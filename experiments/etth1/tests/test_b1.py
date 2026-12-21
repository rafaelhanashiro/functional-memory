"""Full B1 must match the original paired settings and the two independent holdouts."""
from itertools import product

import pytest

from experiments.etth1 import b1, forecast, holdout
from experiments.etth1.prepare import neural_config


def test_b1_grid_and_holdouts():
    grid, _, old = b1.plan()
    primary = set(product([336], [96], [1, 8], holdout.MODES, [.001, .0001], holdout.SEEDS))
    extra = {(c, h, 1, mode, .001, seed)
             for (c, h), mode, seed in product([(96, 96), (720, 96), (336, 336)], ["none", "last"], holdout.SEEDS)
             if seed in (11, 23, 37) or (mode == "last" and c != 720)}
    expected = primary | extra
    parents = set(product([336], [96], [1], holdout.MODES, [.001], holdout.SEEDS))
    assert len(parents) == 30
    assert len(grid) == len(expected) == 152
    for i, (_, keep, recipe) in enumerate(grid):
        data, model = recipe["data"], recipe["model"]
        settings = data["dataset_config"]
        key = (settings["context"], settings["horizon"], settings["patch_len"], settings["centering"],
               recipe["optim"]["learning_rate"], recipe["train"]["seed"])
        expected.remove(key)
        assert keep == (key in parents) == (i < 30)
        assert settings["epochs"] == 50
        assert data["batch_size"] == 64
        assert data["sequence_length"] == key[0] // key[2]
        assert recipe["train"]["dtype"] == "float32"
        assert (model["attention_b1"], model["attention_backend"]) == ("full", "fused")
        assert model["attention_b1_learn_cutoff"] and model["attention_b1_cutoff"] == 6.0
        assert model["attention_output_scaling"] == "none"
        assert model["initialization"] == "transformer_reference"
    assert old["transfer"]["scaling"] == "ETTh1_train"
    assert {rid for rid, keep, _ in grid if keep} == {
        p["run_id"] for p in old["parents"] if p["mechanism"] == "query"
    }


def test_b1_mechanism_and_wrong_parent():
    config = neural_config("b1", 11, 336, 96, 1, "last")
    assert forecast.mechanism(config.model) == "b1"
    with pytest.raises(ValueError, match="unexpected holdout coordinate"):
        holdout.panel_recipe(["r80c7f4b85885"], "r9e6ada61915f", variants=("b1",))
