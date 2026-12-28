import json
from collections import Counter

import pytest
import yaml

from results.time_series_bea import report


@pytest.fixture
def selection():
    return yaml.safe_load((report.HERE / "selection.yaml").read_text())


def test_generated_files_match():
    for path, text in report.render().items():
        assert text.encode() == path.read_bytes(), path


def test_matched_scores():
    data = json.loads(report.SITE.read_text())
    runs = {r["model"]: r for r in data["runs"]}
    assert (data["seed"], data["steps"]) == (11, 50000)
    assert runs.keys() == report.MODELS
    assert len({r["run_id"] for r in runs.values()}) == 6
    for run in runs.values():
        configs = run["configs"]
        assert len({name.split("/")[0] for name in configs}) == 28
        assert Counter(name.split("/")[-1] for name in configs) == {"short": 55, "medium": 21, "long": 21}
        assert set(run["domains"]) == {row["domain"] for row in configs.values()}
    point = "point_mase_ratio"
    assert min(runs, key=lambda m: runs[m]["aggregate"][point]) == "tpa_geom"
    assert sum(c[point] < runs["softmax"]["configs"][k][point]
               for k, c in runs["tpa_geom"]["configs"].items()) == 50
    l2, mos = runs["tpa_l2"]["aggregate"], runs["mos"]["aggregate"]
    assert l2["wql"] < mos["wql"]
    assert l2["wql_arithmetic"] > mos["wql_arithmetic"]


def test_rejects_stale_inputs(selection):
    selection["runs"][0]["sources"]["completion.json"]["sha256"] = "changed"
    with pytest.raises(ValueError, match="differ from the selection"):
        report.collect(selection)


def test_rejects_swapped_models(selection):
    first, second = selection["runs"][:2]
    first["role"], second["role"] = second["role"], first["role"]
    with pytest.raises(ValueError, match="Unexpected recipe or outcome"):
        report.collect(selection)


def test_rejects_partial_or_misreported_benchmark(selection):
    entry = selection["runs"][0]
    path = report.ROOT / "experiments" / entry["study"] / "runs" / entry["run_id"]
    scores = json.loads((path / "completion.json").read_text())["scores"]
    scores["aggregate"]["wql"] *= 2
    with pytest.raises(ValueError, match="Inconsistent"):
        report._scores(scores, selection["settings"]["metrics"])
    scores["configs"].popitem()
    with pytest.raises(ValueError, match="Incomplete"):
        report._scores(scores, selection["settings"]["metrics"])
