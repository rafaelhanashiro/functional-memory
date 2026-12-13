"""Univariate ETTh1 windows and direct forecasting baselines."""

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from scaffolds.transformer.data.corpora.etth1.build import MANIFEST


SOURCE = json.loads(MANIFEST.read_bytes())
ENDS = SOURCE["split_ends_exclusive"]
RIDGE_ALPHAS = (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)


def raw_values(path: str | Path, source: dict) -> np.ndarray:
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != source["sha256"]:
        raise ValueError(f"ETT checksum mismatch for {path}")
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    values = np.fromiter((float(row[source["target"]]) for row in rows), dtype=np.float64)
    if len(values) != source["rows"] or not np.all(np.isfinite(values)):
        raise ValueError("Invalid hourly observations")
    return values


def load_series(path: str | Path, *, transfer=None) -> np.ndarray:
    """For either station, scale OT using only the ETTh1 training period."""
    values = raw_values(path, SOURCE)
    train = values[:ENDS["train"]]
    if transfer is not None:
        values = raw_values(*transfer)
    return ((values - train.mean()) / train.std()).astype(np.float32)


def windows(
    series: np.ndarray, split: str, context: int, horizon: int
) -> tuple[np.ndarray, np.ndarray]:
    """Hourly forecast origins with all targets in the split and only past inputs."""
    first = {"train": 0, "val": ENDS["train"], "test": ENDS["val"], "holdout": ENDS["test"]}
    if split not in first or context < 1 or horizon < 1:
        raise ValueError("Expected train, val, test or holdout and positive window lengths")
    start = max(0, first[split] - context)
    stop = SOURCE["rows"] if split == "holdout" else ENDS[split]
    if len(series) < stop or context + horizon > stop - start:
        raise ValueError(f"Insufficient observations for {context} → {horizon} on {split}")
    segment = np.asarray(series[start:stop], dtype=np.float32)
    blocks = np.lib.stride_tricks.sliding_window_view(segment, context + horizon)
    return blocks[:, :context], blocks[:, context:]


def select_linear(series: np.ndarray, context: int, horizon: int, split: str = "test",
                  *, target_series=None) -> tuple[np.ndarray, float]:
    """Train a direct ridge forecast with an unpenalized intercept and select by validation MSE.

    Each lead minimizes mean squared training error plus alpha times the squared
    weight norm. The fitted model uses only training targets, even after selection.
    """
    train_x, train_y = windows(series, "train", context, horizon)
    val_x, val_y = windows(series, "val", context, horizon)
    x_mean = train_x.mean(axis=0, dtype=np.float64)
    y_mean = train_y.mean(axis=0, dtype=np.float64)
    x = train_x - x_mean
    y = train_y - y_mean
    eigenvalues, basis = np.linalg.eigh(x.T @ x / len(x))
    projected_targets = basis.T @ (x.T @ y / len(x))
    val_features = (val_x - x_mean) @ basis
    residual = val_y - y_mean
    cutoff = np.finfo(np.float64).eps * context * eigenvalues[-1]

    def weights(alpha):
        scale = eigenvalues + alpha
        inverse = np.divide(1.0, scale, out=np.zeros_like(scale), where=scale > cutoff)
        return inverse[:, None] * projected_targets

    def val_mse(alpha):
        return np.mean((val_features @ weights(alpha) - residual) ** 2)

    alpha = min(RIDGE_ALPHAS, key=val_mse)
    test_x, _ = windows(series if target_series is None else target_series, split, context, horizon)
    forecast = (test_x - x_mean) @ (basis @ weights(alpha)) + y_mean
    return forecast.astype(np.float32), alpha


def baselines(
    series: np.ndarray, context: int, horizon: int, split: str = "test", *, target_series=None
) -> tuple[dict[str, np.ndarray], float]:
    """Return forecasts for persistence, daily repetition and ridge, plus its alpha."""
    target = series if target_series is None else target_series
    x, _ = windows(target, split, context, horizon)
    daily, _ = windows(target, split, 24, horizon)
    linear, alpha = select_linear(series, context, horizon, split, target_series=target)
    predictions = {
        "last": np.broadcast_to(x[:, -1:], linear.shape),
        "day": daily[:, np.arange(horizon) % 24],
        "linear": linear,
    }
    return predictions, alpha
