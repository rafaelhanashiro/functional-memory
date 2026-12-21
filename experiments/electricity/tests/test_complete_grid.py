"""The full comparison shares data and optimization with the query controls."""
from collections import Counter
from itertools import product

import pytest

from experiments.electricity import complete_grid as grid, prepare, prepare_horizon as day
from scaffolds.transformer.configs import config_to_dict


def test_early_pairing():
    cfg = prepare.neural("query", "random", 11, .001, customers=8, customer_offset=64, patch=4)
    control = config_to_dict(cfg)
    targets = {t.family: t for t in grid.additions("control", control)}
    assert set(targets) == {"linear", "gdn", "sos4", "sos8", "exp"}
    for target in targets.values():
        grid.check_match(target, control)
        assert not target.keep
    assert targets["gdn"].recipe["implementation"] == "native_fla"
    assert tuple(targets["linear"].recipe["model"]["attention_fixed_coefficients"]) == (0., 1.)
    for degree in (4, 8):
        m = targets[f"sos{degree}"].recipe["model"]
        assert m["attention_degree"] == degree
        assert m["attention_score_transform"] == "softplus"
        assert m["attention_score_prefactor"] == "exp"
        assert m["attention_coefficient_parameterization"] == "sum_of_squares"
    targets["exp"].recipe["data"]["dataset_config"]["customer_offset"] = 0
    with pytest.raises(ValueError, match="customer_offset"):
        grid.check_match(targets["exp"], control)


def test_horizon_coverage():
    counts, labels = Counter(), set()
    for shape, heads, mode, seed, variant in product(
            (day.ORIGINAL, *day.LARGER), (1, 2, 4), ("direct", "residual"), day.SEEDS,
            ("poly_base", "poly_query", "poly_coeff")):
        cfg = config_to_dict(day.recipe(variant, heads, mode, seed, shape=shape))
        for target in grid.additions("control", cfg):
            grid.check_match(target, cfg)
            assert target.label not in labels
            labels.add(target.label)
            model = target.recipe["model"]
            assert model["attention_normalization"] == (target.family == "softmax")
            counts[target.recipe["data"]["dataset_config"]["horizon_variant"]] += 1
    assert counts == {"softmax_base": 84, "softmax_query": 90, "softmax_temp": 90, "linear_query": 90}


def test_array_order_and_offsets(tmp_path):
    import csv
    from experiments.electricity import grid_arrays

    plan = tmp_path / "plan.tsv"
    labels = ["electricity-linear-all-l12d384-n241-c336-p8-s11-lr0.0001-t10000-constant-split-variance",
              "electricity-horizon-softmax_base-direct-h2-s53-split-variance",
              "electricity-horizon-linear_query-direct-h4-s23-split-variance",
              "electricity-horizon-softmax_temp-residual-h2-s11-split-variance",
              "electricity-gdn-last-l4d128-n32-c336-p8-s11-lr0.0001-t10000-split-variance"]
    labels = [label for label, count in zip(labels, (12, 39, 135, 180, 1348)) for _ in range(count)]
    with plan.open("w") as out:
        writer = csv.writer(out, delimiter="\t")
        writer.writerow(["index", "run_id", "label", "keep"])
        for i, label in enumerate(reversed(labels)):
            writer.writerow([3910 + i, f"r{i}", label, int(i == 0)])
    seen = []
    groups = list(grid_arrays.arrays(plan))
    assert [g["nice"] for g in groups] == sorted(g["nice"] for g in groups)
    for g in groups:
        for piece in g["indices"].split(","):
            lo, *end = map(int, piece.split("-"))
            hi = end[0] if end else lo
            assert 0 <= lo <= hi < 1000
            seen.extend(range(g["offset"] + lo, g["offset"] + hi + 1))
    assert sorted(seen) == list(range(3910, 3910 + 1714))
