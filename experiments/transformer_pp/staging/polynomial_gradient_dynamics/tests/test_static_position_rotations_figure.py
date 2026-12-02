from experiments.transformer_pp.staging.polynomial_gradient_dynamics.plot_static_position_rotations import HERE, render


def test_static_position_figure_regenerates(tmp_path):
    output = tmp_path / "positions.png"
    render(output)
    assert output.read_bytes() == (HERE / "static_position_rotations.png").read_bytes()
