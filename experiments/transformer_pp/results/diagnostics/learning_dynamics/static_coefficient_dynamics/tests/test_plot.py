import numpy as np

from experiments.transformer_pp.results.diagnostics.learning_dynamics.static_coefficient_dynamics.plot import (
    HERE, render, summarize,
)


def test_signed_percent_change_and_median_of_evaluated_heads():
    effective = [[[0, 2, 1], [8, 0, 0], [0, 4, 0]]]
    taylor = np.array([1., 1., .5])
    powers = np.array([[1, 1], [-2, 0], [4, 0]])
    changes, weights = summarize(effective, taylor, powers)
    np.testing.assert_allclose(changes, [500/3, 100, -100/3])
    # At -2, evaluating the heads gives weights 0, 8, -8. Pooling their
    # coefficients before evaluating would give a different median weight.
    np.testing.assert_array_equal(weights, [0, 0])


def test_published_figure_reproduces(tmp_path):
    out = tmp_path / "regenerated.png"
    render(out)
    assert out.read_bytes() == (HERE / "static_coefficient_dynamics.png").read_bytes()
