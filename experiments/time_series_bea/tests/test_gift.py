"""Deterministic GIFT-Eval checks, including an optional real-data parity test."""
import collections
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from experiments.time_series_bea import gift


def task(name):
    return gift.Task(name, "Energy", 2.0, 0.5)


def test_origins_and_horizons():
    cfg = task("electricity/W/short")
    assert cfg.horizon == 8
    assert cfg.windows(100) == 2
    origins = list(gift._origins([np.arange(100), np.arange(103)], cfg))
    assert [len(h) for h, _ in origins] == [84, 92, 87, 95]
    for h, y in origins:
        np.testing.assert_array_equal(y, np.arange(len(h), len(h) + 8))
    assert cfg.windows(10000) == 20
    assert task("m4_daily/D/short").horizon == 14
    assert task("m4_daily/D/short").windows(10000) == 1
    assert task("bizitobs_service/10S/long").horizon == 900
    assert task("electricity/15T/medium").horizon == 480
    assert task("electricity/15T/medium").season == 96


def test_feedback_uses_points_only():
    inputs = []

    def predict(x, mask):
        inputs.append((x.copy(), mask.copy()))
        y = np.full((len(x), 128, 10), -1, np.float32)
        y[:, :, 0] = x[:, -1:] + np.arange(1, 129)
        return y

    out = gift.rollout(predict, np.zeros((1, 132), np.float32), np.zeros((1, 132), bool), 259)
    assert out.shape == (1, 259, 10)
    np.testing.assert_array_equal(out[0, :, 0], np.arange(1, 260))
    assert len(inputs) == 3
    assert inputs[1][1].sum() == 128
    assert inputs[2][1].all()
    np.testing.assert_array_equal(inputs[2][0][0], np.arange(125, 257))


def test_masked_metrics():
    # Missing labels never enter either metric. A zero scale masks MASE only.
    assert gift._seasonal_error(np.array([0., 1., np.nan, 5., 6.]), 2) == 4
    assert gift._seasonal_error(np.array([2., 5.]), 24) == 3
    assert gift._seasonal_error(np.zeros(9), 3) == 0
    scores = gift._Scores()
    prediction = np.zeros((2, 2, 10))
    prediction[..., 0] = 1.0
    scores.add(np.array([[3., np.nan], [2., 0.]]), prediction, np.array([2., 0.]))
    row = scores.result(task("ett1/H/short"))
    assert row["labels"] == 3 and row["mase_labels"] == 1
    assert row["point_mase_ratio"] == 0.5
    assert row["median_mase_ratio"] == 0.75
    assert row["wql"] == 1
    assert row["wql_ratio"] == 2
    other = dict(row, wql=4.0)
    assert gift._aggregate([row, other])["wql"] == 2
    assert gift._aggregate([row, other])["wql_arithmetic"] == 2.5


def test_score_full_history_and_left_padding():
    seen = []

    def forecast(values, mask):
        seen.append((values.copy(), mask.copy()))
        return np.zeros((len(values), 128, 10))

    cfg = task("m4_yearly/A/short")
    row = gift._score(cfg, [np.arange(20, dtype=np.float32)], forecast, 16384, 2, 8)
    assert row["point_mase"] == 16.5
    values, mask = seen[0]
    assert values.shape == (2, 512) and mask[0].sum() == 14
    np.testing.assert_array_equal(values[0, -14:], np.arange(14))
    # Truncation affects the model input only, never the seasonal scale.
    row = gift._score(cfg, [np.array([0., 9., 9., 9.] + [3.] * 6)], forecast, 2, 1, None)
    assert row["point_mase"] == 1.0
    assert seen[1][0].shape == (1, 2)


def test_eval_replays_completed_config(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    name = "ett1/H/short"
    file = gift.arrow_path(name)
    path = tmp_path / file
    path.parent.mkdir(parents=True)
    x = np.arange(500, dtype=np.float32)
    table = pa.table({"target": pa.array([[x, x + 5]], type=pa.list_(pa.list_(pa.float32()), 2))})
    with pa.ipc.new_stream(str(path), table.schema) as f:
        f.write_table(table)
    meta = tmp_path / "manifest.json"
    meta.write_text(json.dumps({"sha256": {file: hashlib.sha256(path.read_bytes()).hexdigest()}}))
    monkeypatch.setattr(gift, "MANIFEST", meta)
    monkeypatch.setattr(gift, "tasks", lambda _: {name: task(name)})
    saved = {}

    def forecast(values, mask):
        return np.zeros((len(values), 128, 10))

    first = gift.evaluate(tmp_path, forecast, 256, 3, on_config=saved.__setitem__)
    assert saved[name]["series"] == 2 and saved[name]["windows"] == 2
    assert saved[name]["labels"] == 192
    assert gift.evaluate(tmp_path, None, 256, 3, completed=saved) == first
    with pytest.raises(ValueError, match="config IDs"):
        gift.evaluate(tmp_path, forecast, 256, 3, configs=[name] * 2)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        gift.evaluate(tmp_path, forecast, 256, 3)


@pytest.mark.skipif("GIFT_EVAL" not in os.environ, reason="requires the pinned GIFT-Eval data")
def test_real_benchmark():
    root = Path(os.environ["GIFT_EVAL"])
    tasks = gift.tasks(root)
    assert collections.Counter(key.split("/")[-1] for key in tasks) == {
        "short": 55, "medium": 21, "long": 21,
    }
    assert len({task.domain for task in tasks.values()}) == 7

    def naive(values, mask):
        return np.repeat(values[:, -1:, None], 1280, axis=2).reshape(-1, 128, 10)

    # Daily and weekly GIFT-Eval use a one-step lag.
    scores = gift.evaluate(root, naive, 16384, 32, bucket_patch=8,
                           configs=["us_births/D/short", "saugeen/W/short"])
    for row in scores["configs"].values():
        assert row["point_mase_ratio"] == pytest.approx(1., rel=1e-5)

    # Reconstruct Seasonal Naive independently, using last-value imputation
    # only for the prediction. GluonTS masks missing pairs in the MASE scale.
    windows = 0
    for name, cfg in tasks.items():
        series = gift._series(root / gift.arrow_path(name))
        total, count = 0., 0
        for history, target in gift._origins(series, cfg):
            windows += 1
            scale = gift._seasonal_error(history, cfg.season)
            if not scale:
                continue
            cycle = history[-cfg.season:]
            if not np.isfinite(cycle).all():
                valid = np.isfinite(history)
                idx = np.maximum.accumulate(np.where(valid, np.arange(len(history)), 0))
                cycle = history[np.maximum(idx[-cfg.season:], valid.argmax())]
            prediction = np.resize(cycle, cfg.horizon)
            total += float(np.nansum(np.abs(target - prediction), dtype=np.float64)) / scale
            count += int(np.isfinite(target).sum())
        assert total / count == pytest.approx(cfg.seasonal_naive_mase, rel=1e-6), name
    assert windows == 371_330
