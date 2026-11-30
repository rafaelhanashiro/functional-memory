import numpy as np

from experiments.transformer_pp.staging.polynomial_gradient_dynamics.plot_negative_score_trajectories import (
    HERE, head_weights, render,
)


def test_evaluates_effective_polynomial_per_head_before_pooling():
    # At s = -2, the three weights are 0, 8, -8. Pooling coefficients first gives -4.
    effective = [[[0, 2, 1], [8, 0, 0], [0, 4, 0]]]
    weights = head_weights(effective, [-2, 0])
    np.testing.assert_array_equal(weights, [[0, 0], [8, 8], [-8, 0]])
    assert np.median(weights[:, 0]) == 0


def test_published_figure_and_head_counts_reproduce(tmp_path, capsys):
    destination = tmp_path / "trajectories.png"
    render(destination)
    assert destination.read_bytes() == (HERE / "negative_score_trajectories.png").read_bytes()
    original, repeat = capsys.readouterr().out.splitlines()
    assert "4/210 heads" in original and "177/210 heads" in original
    assert "2/210 heads" in repeat and "176/210 heads" in repeat
