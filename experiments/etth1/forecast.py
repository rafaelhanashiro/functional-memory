"""Direct multi-step forecasting from a single causal hidden state."""
from __future__ import annotations

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from experiments.etth1.data import ENDS
from scaffolds.transformer.training.forecast import (
    best_row, commit_epoch, make_update, mechanism, pilot, predictions, prune, restore, save,
)


def input_patches(x, patch_len, centering):
    """Only observed history enters the model or determines the output offset."""
    if centering not in {"none", "last", "residual"}:
        raise ValueError(f"Unknown centering {centering}")
    offset = x[:, -1:] if centering != "none" else 0.0
    history = x - offset if centering == "last" else x
    return history.reshape(len(x), -1, patch_len), offset


def functions(graphdef, patch_len, centering):
    def predict(params, x):
        patches, offset = input_patches(x, patch_len, centering)
        model = nnx.merge(graphdef, params)
        return model(patches, last_only=True) + offset

    def loss(params, x, y, mask):
        errors = predict(params, x) - y
        return jnp.sum(jnp.mean(errors ** 2, axis=1) * mask) / jnp.sum(mask)

    return make_update(loss), jax.jit(predict)


def batches(x, y, batch_size, seed, epoch):
    """An independent deterministic permutation per epoch, including its partial batch."""
    order = np.random.default_rng([seed, epoch]).permutation(len(x))
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        valid = np.arange(batch_size) < len(indices)
        padded = np.pad(indices, (0, batch_size - len(indices)), mode="edge")
        yield x[padded], y[padded], valid


def scores(y, pred):
    if y.shape != pred.shape:
        raise ValueError(f"Expected {y.shape}, got {pred.shape}")
    diff = np.asarray(pred, dtype=np.float64) - y
    if not np.all(np.isfinite(diff)):
        raise FloatingPointError("Non-finite forecast")
    return float(np.mean(diff ** 2)), float(np.mean(np.abs(diff)))


def test_scores(x, y, pred):
    """Compact error profiles and three preselected test forecasts, in standardized units."""
    mse, mae = scores(y, pred)
    sq = (np.asarray(pred, dtype=np.float64) - y) ** 2
    positions = (0, len(x) // 2, len(x) - 1)
    return {
        "test_mse": mse, "test_mae": mae, "test_windows": len(x),
        "test_mse_by_lead": sq.mean(axis=0).tolist(),
        "test_mse_by_day": [float(sq[i:i + 24].mean()) for i in range(0, len(x), 24)],
        "examples": [{
            "origin": ENDS["val"] + i,
            "history": x[i, -48:].tolist(),
            "target": y[i].tolist(),
            "prediction": pred[i].tolist(),
        } for i in positions],
    }
