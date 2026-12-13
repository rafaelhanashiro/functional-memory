import hashlib

import numpy as np
import pytest

from experiments.etth1 import data


def test_load_verifies_bytes_and_uses_training_statistics(tmp_path, monkeypatch):
    path = tmp_path / "example.csv"
    raw = b"date,OT\na,2\nb,4\nc,101\n"
    path.write_bytes(raw)
    monkeypatch.setitem(data.SOURCE, "sha256", hashlib.sha256(raw).hexdigest())
    monkeypatch.setitem(data.SOURCE, "rows", 3)
    monkeypatch.setitem(data.ENDS, "train", 2)
    values = data.load_series(path)
    assert values.dtype == np.float32
    np.testing.assert_array_equal(values, [-1, 1, 98])
    path.write_bytes(raw + b"d,1000\n")
    with pytest.raises(ValueError, match="checksum"):
        data.load_series(path)


@pytest.mark.parametrize(
    "split, count, start, stop",
    [("train", 8209, 336, 8640), ("val", 2785, 8640, 11520), ("test", 2785, 11520, 14400),
     ("holdout", 2925, 14400, 17420)],
)
def test_full_horizon_inside_split(split, count, start, stop):
    series = np.arange(17420, dtype=np.float32)
    x, y = data.windows(series, split, 336, 96)
    assert x.shape == (count, 336)
    assert y.shape == (count, 96)
    np.testing.assert_array_equal(x[:, -1], y[:, 0] - 1)
    np.testing.assert_array_equal(y[:, 0], np.arange(start, stop - 95))
    np.testing.assert_array_equal(x[0], series[start - 336:start])
    np.testing.assert_array_equal(y[-1], series[stop - 96:stop])


def test_baselines_and_linear_fit_use_only_available_history():
    series = np.random.default_rng(18).normal(7, 2, 14400).astype(np.float32)
    context, horizon = 24, 29
    predictions, alpha = data.baselines(series, context, horizon)
    test_start = data.ENDS["val"]
    np.testing.assert_array_equal(predictions["last"][0], np.full(horizon, series[test_start - 1]))
    np.testing.assert_array_equal(predictions["day"][0], series[test_start - 24 + np.arange(horizon) % 24])

    # Independent direct solve for the selected ridge objective, including its intercept.
    train_x, train_y = data.windows(series, "train", context, horizon)
    preds = predictions["linear"]
    design = np.column_stack((train_x, np.ones(len(train_x))))
    penalty = np.diag([alpha * len(train_x)] * context + [0])
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ train_y)
    expected = np.r_[series[test_start - context:test_start], 1] @ coefficients
    np.testing.assert_allclose(preds[0], expected, atol=1e-6)
    series[test_start:] += 1000
    changed, changed_alpha = data.select_linear(series, context, horizon)
    assert changed_alpha == alpha
    np.testing.assert_array_equal(changed[0], preds[0])


def test_transfer_uses_only_source_scaling(tmp_path, monkeypatch):
    source = tmp_path / "first.csv"
    other = tmp_path / "second.csv"
    source.write_bytes(b"date,OT\na,2\nb,4\nc,100\n")
    other.write_bytes(b"date,OT\na,5\nb,11\nc,8\n")
    monkeypatch.setitem(data.SOURCE, "sha256", hashlib.sha256(source.read_bytes()).hexdigest())
    monkeypatch.setitem(data.SOURCE, "rows", 3)
    monkeypatch.setitem(data.ENDS, "train", 2)
    manifest = dict(data.SOURCE, sha256=hashlib.sha256(other.read_bytes()).hexdigest())
    actual = data.load_series(source, transfer=(other, manifest))
    np.testing.assert_array_equal(actual, [2, 8, 5])


def test_transfer_baselines_do_not_train_on_target():
    source = np.random.default_rng(4).normal(size=17420).astype(np.float32)
    target = source.copy()
    target[:data.ENDS["train"]] += 20
    control, alpha = data.baselines(source, 24, 7)
    transfer, other_alpha = data.baselines(source, 24, 7, target_series=target)
    assert alpha == other_alpha
    for method in control:
        np.testing.assert_array_equal(transfer[method], control[method])
    tail, tail_alpha = data.baselines(source, 24, 7, split="holdout")
    assert alpha == tail_alpha
    np.testing.assert_array_equal(tail["last"][0], np.full(7, source[14399]))
