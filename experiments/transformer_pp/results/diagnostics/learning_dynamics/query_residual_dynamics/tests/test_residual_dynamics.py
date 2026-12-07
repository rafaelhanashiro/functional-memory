import csv
from math import exp

import numpy as np
import pytest
import yaml

from experiments.transformer_pp.results.diagnostics.learning_dynamics.query_residual_dynamics import plot


@pytest.mark.parametrize("form,expected", [
    ("exp_add", exp(-4) - 3),
    ("exp_product", exp(-4) * (1 - 3)),
])
def test_summarize(form, expected):
    # Condition on each query first, then take the median across distinct coefficient sets.
    # At score −4 the residuals for these three queries are 0, −3 and −4.
    data = dict(coefficients=np.array([[0, 0], [1, 1], [4, 2]]), orders=np.array([0, 1]),
                bin_edges=np.array([-np.inf, 0, np.inf]),
                bias_abs=np.array([[1, 0], [3, 12]]), pair_count=np.array([[1, 0], [5, 2]]))
    np.testing.assert_allclose(plot.summarize(data, form, -4), (expected, 4/16, 6/8))


def test_figure_regenerates(tmp_path):
    selection = yaml.safe_load((plot.HERE / "selection.yaml").read_text())
    output = tmp_path / "figure.png"
    plot.render(selection, output)
    assert output.read_bytes() == (plot.HERE / "residual_dynamics.png").read_bytes()


def test_perplexities_match_selected_roles():
    selection = yaml.safe_load((plot.HERE / "selection.yaml").read_text())
    with (plot.HERE / plot.PPL).open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    assert [(r["run_id"], r["form"], r["constant"]) for r in rows] == [
        (r["run_id"], r["form"], r["constant"]) for r in selection["runs"]]
    for row in rows:
        assert int(row["best_step"]) <= int(row["terminal_step"])
        assert float(row["best_ppl"]) <= float(row["terminal_ppl"])
