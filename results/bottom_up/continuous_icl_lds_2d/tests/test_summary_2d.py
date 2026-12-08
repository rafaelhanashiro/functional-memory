"""Byte-identical regeneration test for the 2D (d x H) 4x-data continuous LDS and ICL summary and figures."""

from __future__ import annotations

import csv

from results.bottom_up.continuous_icl_lds_2d import summarize


def test_continuous_icl_lds_2d_summary_and_plots_regenerate(tmp_path, monkeypatch):
    source = summarize.HERE
    (tmp_path / "selection.yaml").write_bytes((source / "selection.yaml").read_bytes())
    monkeypatch.setattr(summarize, "HERE", tmp_path)
    summarize.summarize()

    assert (tmp_path / "summary.csv").read_bytes() == (source / "summary.csv").read_bytes()
    with (tmp_path / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 432

    for task in summarize.TASKS:
        png = f"{task}.png"
        assert (tmp_path / png).read_bytes() == (source / png).read_bytes()
