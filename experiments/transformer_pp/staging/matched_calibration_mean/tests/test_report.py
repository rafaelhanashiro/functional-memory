import math

import pytest

from experiments.transformer_pp.staging.matched_calibration_mean.report import paired_summary, sequence_losses


def test_recipient_order_and_loss_pairing():
    rows = [{"condition": "native", "sequence_nll": [3., 1., 2.]},
            {"condition": "calibration_mean", "sequence_nll": [3.5, 1.5, 2.5]}]
    values = sequence_losses([66, 64, 65], rows, range(64, 67))
    assert values["native"] == [1., 2., 3.]
    summary = paired_summary("Query", values["native"], values["calibration_mean"])
    assert summary["nll_ci_low"] == summary["nll_ci_high"] == .5
    assert summary["delta_ppl"] == pytest.approx(math.exp(2.5)-math.exp(2.0))
    with pytest.raises(ValueError, match="exactly once"):
        sequence_losses([64, 64, 66], rows, range(64, 67))


def test_summary_regenerates(tmp_path):
    from experiments.transformer_pp.staging.matched_calibration_mean.report import TOPIC, write_summary

    path = tmp_path / "summary.csv"
    write_summary(path)
    assert path.read_bytes() == (TOPIC / "summary.csv").read_bytes()
