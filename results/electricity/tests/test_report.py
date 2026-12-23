"""Every pinned model uses the same runs and seed pairs in the report and web tables."""

import csv
import json
from statistics import fmean

import pytest
import yaml

from results.electricity import report


def test_selected_runs_match_the_site():
    with (report.SITE_DATA / "electricity-runs.csv").open() as stream:
        selected = {}
        for row in csv.DictReader(stream):
            model = row["model"]
            budget = int(row["layers_budget"])
            if model == "b1_l1":  # Additional website model outside this report's selection.
                continue
            if model == "ridge":
                seeds = (11,)
            elif (model in report.MODELS and int(row["heads"]) == budget // 2
                  and row["variant"] == "base" and row["objective"] == "all"
                  and float(row["peak_lr"]) == report.RATES[budget] and row["constant"] == "1"):
                seeds = report.SIZE_SEEDS[budget]
            else:
                continue
            for seed in seeds:
                selected[model, budget, seed] = row[str(seed)]
    runs = yaml.safe_load((report.HERE / "selection.yaml").read_text())["runs"]
    assert len(runs) == len(set(selected.values())) == 181
    assert {(run["role"], run["layers_budget"], run["seed"]): run["run_id"] for run in runs} == selected


def test_paired_reduction():
    # Differences of 1, 0, 2, 0, 2 have sample variance 1. Pair before averaging.
    baseline = [10, 20, 30, 40, 50]
    result = report.reduction([9, 20, 28, 40, 48], baseline)
    assert result["wins"] == 3
    radius = 2.7764451052 / 5**0.5
    for key, value in [("gain", 1), ("low", 1 - radius), ("high", 1 + radius)]:
        assert result[key] == pytest.approx(100 * value / fmean(baseline))
    assert result["low"] < 0
    assert report.reduction([2] * 10, [1] * 10)["high"] == -100
    with pytest.raises(ValueError):
        report.reduction([2] * 5, [1] * 4)


def test_report_numbers_and_regeneration():
    data, ridge = report.comparison()
    site = json.loads((report.SITE_DATA / "time-series.json").read_text())
    # The website includes one additional model outside this selection.
    table = site["scaling"][0]["tables"][0]
    table["rows"] = [row for row in table["rows"] if row[0]["text"] != report.MODELS["b1_l1"]]
    assert data["scaling"] == site["scaling"]
    *neural, baseline_row = table["rows"]
    assert baseline_row[1]["value"] == ridge
    assert round(ridge, 6) == 0.146361
    for i, (layers, item) in enumerate(zip(report.SIZES, data["comparisons"], strict=True), 1):
        assert item["size"] == report.SIZES[layers]
        assert item["seeds"] == len(report.SIZE_SEEDS[layers])
        means = {row[0]["text"]: row[i]["value"] for row in neural}
        for group, key in [(report.POLYNOMIALS, "polynomial"), (report.BASELINES, "baseline")]:
            assert item[key] == min(group, key=lambda m: means[report.MODELS[m]])
        for model in report.POLYNOMIALS:
            for baseline in report.BASELINES:
                pair = item["pairs"][model][baseline]
                gain = 100 * (1 - means[report.MODELS[model]] / means[report.MODELS[baseline]])
                assert pair["gain"] == pytest.approx(gain)
                assert (pair["low"] + pair["high"]) / 2 == pytest.approx(gain)
                assert 0 <= pair["wins"] <= item["seeds"]
        pair = item["pairs"][item["polynomial"]][item["baseline"]]
        assert abs(pair["gain"]) < 0.4 and pair["low"] < 0 < pair["high"]
        for baseline in ("linear", "gdn"):
            assert item["pairs"]["b1"][baseline]["wins"] == item["seeds"]
    document = (report.HERE / "README.md").read_text()
    assert report.render(document) == document
