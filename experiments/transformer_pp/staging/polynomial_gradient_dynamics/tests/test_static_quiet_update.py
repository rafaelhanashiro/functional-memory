from pathlib import Path

from experiments.transformer_pp.staging.polynomial_gradient_dynamics.plot_static_quiet_update import render


def test_quiet_step_figure_reproduces_from_committed_measurements(tmp_path):
    destination = tmp_path / "quiet_update.png"
    render(destination)
    published = Path(__file__).resolve().parents[1] / "static_quiet_update.png"
    assert destination.read_bytes() == published.read_bytes()
