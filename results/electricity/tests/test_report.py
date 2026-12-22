"""The report and web tables compare the same runs and seed pairs."""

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
