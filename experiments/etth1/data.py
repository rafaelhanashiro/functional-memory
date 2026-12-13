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


def load_series(path: str | Path) -> np.ndarray:
    """Verify the snapshot and standardize OT with population statistics from train."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE["sha256"]:
        raise ValueError(f"ETTh1 checksum mismatch for {path}")
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    values = np.fromiter((float(row[SOURCE["target"]]) for row in rows), dtype=np.float64)
    if len(values) != SOURCE["rows"] or not np.all(np.isfinite(values)):
        raise ValueError("Invalid ETTh1 observations")
    train = values[:ENDS["train"]]
    return ((values - train.mean()) / train.std()).astype(np.float32)


def windows(
    series: np.ndarray, split: str, context: int, horizon: int
) -> tuple[np.ndarray, np.ndarray]:
    """Hourly forecast origins with all targets in the split and only past inputs."""
    first = {"train": 0, "val": ENDS["train"], "test": ENDS["val"]}
    if split not in first or context < 1 or horizon < 1:
        raise ValueError("Expected train, val, or test and positive window lengths")
    start = max(0, first[split] - context)
    stop = ENDS[split]
    if len(series) < stop or context + horizon > stop - start:
        raise ValueError(f"Insufficient observations for {context} → {horizon} on {split}")
    segment = np.asarray(series[start:stop], dtype=np.float32)
    blocks = np.lib.stride_tricks.sliding_window_view(segment, context + horizon)
    return blocks[:, :context], blocks[:, context:]


def select_linear(series: np.ndarray, context: int, horizon: int) -> tuple[np.ndarray, float]:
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
    test_x, _ = windows(series, "test", context, horizon)
    forecast = (test_x - x_mean) @ (basis @ weights(alpha)) + y_mean
    return forecast.astype(np.float32), alpha


def baselines(
    series: np.ndarray, context: int, horizon: int
) -> tuple[dict[str, np.ndarray], float]:
    """Return test forecasts for persistence, daily repetition and ridge, plus its alpha."""
    x, _ = windows(series, "test", context, horizon)
    daily, _ = windows(series, "test", 24, horizon)
    linear, alpha = select_linear(series, context, horizon)
    predictions = {
        "last": np.broadcast_to(x[:, -1:], linear.shape),
        "day": daily[:, np.arange(horizon) % 24],
        "linear": linear,
    }
    return predictions, alpha
