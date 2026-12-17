"""Scientific equivalence and coverage of the Electricity degree-eight comparison."""
from collections import Counter
from itertools import product

import yaml

from experiments.electricity import degree_eight, linear, prepare, prepare_horizon
from scaffolds.transformer.configs import config_to_dict


def test_coordinate_shares_only_identical_experiments():
    def key(cfg):
        return degree_eight.coordinate(config_to_dict(cfg))

    args = (4, "direct", 11)
    options = dict(shape=(8, 256))
    base = key(prepare_horizon.recipe("poly_base", *args, **options))
    for variant in ("query1", "query2"):
        assert key(linear.recipe(variant, *args, **options)) == base
    original = prepare.neural("query", "all", 11, .0001, depth=8, width=256, degree=8, constant_feature=True)
    assert key(original) == base
    for variant in ("poly_query", "poly_coeff"):
        assert key(prepare_horizon.recipe(variant, *args, **options)) != base
    for variant in ("linear", "affine"):
        assert key(linear.recipe(variant, *args, **options)) != base
    for h, mode, seed in ((2, "direct", 11), (4, "residual", 11), (4, "direct", 23)):
        assert key(prepare_horizon.recipe("poly_base", h, mode, seed, **options)) != base
    original.data.dataset_config.pop("constant_feature")
    assert key(original) != base


def test_selection_has_one_target_per_setting():
    selection = yaml.load(degree_eight.SELECTION.read_bytes(), Loader=yaml.CSafeLoader)
    entries = selection["runs"]
    assert len({e["run_id"] for e in entries}) == len(entries)
    assert Counter(e["role"] for e in entries) == {"control": 1040, "new": 738, "reused": 86}
    targets = {e["run_id"]: e for e in entries if e["degree"] == 8}
    assert len(targets) == 824
    assert {e["target_id"] for e in entries if e["role"] == "control"} == set(targets)
    modern = [e for e in targets.values() if e["group"] == "modern"]
    axes = ("scale", "family", "forecast_mode", "heads", "seed")
    assert Counter(tuple(e[k] for k in axes) for e in modern) == Counter(product(
        degree_eight.SCALES.values(), ("query", "static", "poly_query", "poly_coeff"),
        ("direct", "residual"), (1, 2, 4), prepare_horizon.SEEDS))
    for e in entries:
        assert all(e[k] == targets[e["target_id"]][k] for k in (*axes, "rate", "steps", "objective",
                                                               "customers", "customer_offset", "patch", "constant_feature"))
