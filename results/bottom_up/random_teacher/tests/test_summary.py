import csv
import json
from pathlib import Path

import numpy as np
import yaml
import pytest

from results.bottom_up.random_teacher import summarize


@pytest.mark.parametrize(
    "name",
    ["selection", "extension", "temperature_01", "two_layer_degree_8", "narrow_l2_linear", "narrow_l2_concave"],
)
def test_paired_table_and_plot_regenerate(tmp_path, monkeypatch, name):
    selection_file = name + ".yaml"
    prefix = "" if name == "selection" else name + "_"
    source = summarize.HERE
    (tmp_path / selection_file).write_bytes((source / selection_file).read_bytes())
    monkeypatch.setattr(summarize, "HERE", tmp_path)
    summarize.summarize(selection_name=name)
    for name in ("paired_terminal.csv", "learning_curves.csv", "teacher_kl.png"):
        assert (tmp_path / (prefix + name)).read_bytes() == (source / (prefix + name)).read_bytes()

    selection = yaml.safe_load((source / selection_file).read_text())
    with (tmp_path / (prefix + "paired_terminal.csv")).open() as stream:
        pairs = list(csv.DictReader(stream))
    assert len(pairs) == 6
    for pair in pairs:
        entries = [e for e in selection["runs"] if e["teacher"] == pair["teacher"]
                   and e["teacher_seed"] == int(pair["seed"])]
        assert {e["student"] for e in entries} == {"exp", "poly"}
        if not pair["exp_minus_poly_kl"]:
            continue
        reports = {}
        for entry in entries:
            run = summarize.ROOT / selection["study"] / "runs" / entry["run_id"]
            reports[entry["student"]] = json.loads((run / "teacher_kl.json").read_text())
        for field in ("parameters_sha256", "test_manifest_sha256"):
            assert reports["exp"]["reference"][field] == reports["poly"]["reference"][field]
        step = str(selection["steps"][-1])
        delta = (np.mean(reports["exp"]["evaluations"][step]["kl_by_position"])
                 - np.mean(reports["poly"]["evaluations"][step]["kl_by_position"]))
        np.testing.assert_allclose(delta, float(pair["exp_minus_poly_kl"]), rtol=0, atol=1e-12)


def test_fixed_poly_combined_plot_regenerates(tmp_path, monkeypatch):
    source = summarize.HERE
    for name in ("narrow_l2_linear.yaml", "narrow_l2_concave.yaml"):
        (tmp_path / name).write_bytes((source / name).read_bytes())
    monkeypatch.setattr(summarize, "HERE", tmp_path)
    summarize.summarize_fixed_poly_combined()
    png = "narrow_l2_fixed_poly_teacher_kl.png"
    assert (tmp_path / png).read_bytes() == (source / png).read_bytes()
