import math
from pathlib import Path
import runpy

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
plot = runpy.run_path(str(HERE / "plot.py"))


def test_differences_use_distinct_baselines_at_603():
    replay = [{"event": "attribution", "update": 603, "factorial_nll": {
        "before": math.log(40), "coefficients_only": math.log(39), "backbone_only": math.log(44),
        "full": math.log(43), "alternative_backbone_with_actual_coefficients": math.log(42),
    }}]
    pairs = [{"event": "paired_validation", "update": 603,
              "original_nll": math.log(37), "changed_nll": math.log(35)}]
    masked = [{"event": "head_removal", "target": {"update": 603}, "before_nll": math.log(40),
               "control": {"validation_loss": math.log(43)}, "without_row": {"validation_loss": math.log(38)}}]
    deltas, saved = plot["changes"](replay, pairs, masked, [603], [603])
    np.testing.assert_allclose(deltas, [[-1, 4, 3, 2, -2]])
    np.testing.assert_allclose(saved, [2])
    with pytest.raises(ValueError, match="paired_validation"):
        plot["changes"](replay, pairs, masked, [603], [603, 610])


def test_published_figure_reproduces(tmp_path):
    out = tmp_path / "regenerated.png"
    plot["render"](out)
    assert out.read_bytes() == (HERE / plot["FIGURE"]).read_bytes()
