"""Every pinned model uses the same runs and seed pairs in the report and web tables."""

import csv
import json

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


def test_report_numbers_and_regeneration():
    data, ridge = report.comparison()
    site = json.loads((report.SITE_DATA / "time-series.json").read_text())
    # Remove only the additional L1 series. The leaders and every other pair must agree.
    effects = site["reductions"]
    label = effects["models"].pop("b1_l1")
    assert label == "TPA (L1)"
    for item in effects["sizes"]:
        item["pairs"].pop("b1_l1")
    for panel in ("scaling", "original"):
        table = site[panel][0]["tables"][0]
        table["rows"] = [row for row in table["rows"] if row[0]["text"] != label]
    for key, value in data.items():
        assert value == site[key]
    assert round(ridge, 6) == 0.146361
    for item in data["reductions"]["sizes"]:
        pair = item["pairs"][item["polynomial"]][item["baseline"]]
        assert abs(pair["gain"]) < 0.4 and pair["low"] < 0 < pair["high"]
        for baseline in ("linear", "gdn"):
            assert item["pairs"]["b1"][baseline]["wins"] == item["seeds"]
    document = (report.HERE / "README.md").read_text()
    assert report.render(document) == document
