"""Byte-identical regeneration test for the T=512 mixed-degree Chebyshev DS 2D summary and horizon-scaling figures."""

from __future__ import annotations

import csv

from results.bottom_up.mixed_poly_ds_t512 import summarize


def test_mixed_poly_ds_t512_summary_and_plots_regenerate(tmp_path, monkeypatch):
    source = summarize.HERE
    (tmp_path / "selection.yaml").write_bytes((source / "selection.yaml").read_bytes())
    monkeypatch.setattr(summarize, "HERE", tmp_path)
    summarize.summarize()

    assert (tmp_path / "summary.csv").read_bytes() == (source / "summary.csv").read_bytes()
    with (tmp_path / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 104

    for png in ("mixed_poly_ds_t512.png", "mixed_poly_ds_horizon_scaling.png"):
        assert (tmp_path / png).read_bytes() == (source / png).read_bytes()
