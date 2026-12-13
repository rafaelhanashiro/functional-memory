"""Direct multi-step forecasting from a single causal hidden state."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from flax import nnx, serialization
import jax
import jax.numpy as jnp
import numpy as np

from experiments.etth1.data import ENDS
from scaffolds.transformer.training.checkpointing import state_sha256
from scaffolds.transformer.training.metrics import _write_text_atomic
from scaffolds.transformer.training.numerics import update_numerics


def mechanism(model):
    if model.attention_degree is None:
        return "softmax" if model.attention_normalization else "exp"
    return model.attention_coefficient_conditioning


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

    @jax.jit
    def update(state, x, y, mask):
        value, grads = jax.value_and_grad(loss)(state.params, x, y, mask)
        updated = state.apply_gradients(grads=grads)
        return updated, update_numerics(grads, updated.params, value)

    return update, jax.jit(predict)


def batches(x, y, batch_size, seed, epoch):
    """An independent deterministic permutation per epoch, including its partial batch."""
    order = np.random.default_rng([seed, epoch]).permutation(len(x))
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        valid = np.arange(batch_size) < len(indices)
        padded = np.pad(indices, (0, batch_size - len(indices)), mode="edge")
        yield x[padded], y[padded], valid


def predictions(predict, params, x, batch_size):
    out = []
    for start in range(0, len(x), batch_size):
        part = x[start:start + batch_size]
        padded = np.pad(part, ((0, batch_size - len(part)), (0, 0)), mode="edge")
        out.append(predict(params, padded))
    return np.concatenate(jax.device_get(out))[:len(x)]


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


def save(path: Path, state):
    """One atomically published file for this small model and its optimizer."""
    path.mkdir(parents=True, exist_ok=True)
    tmp = path / ".state.tmp"
    leaves = [np.asarray(x) for x in jax.tree.leaves(jax.device_get(state))]
    tmp.write_bytes(serialization.msgpack_serialize(leaves))
    os.replace(tmp, path / "state.msgpack")


def restore(path: Path, template):
    leaves, tree = jax.tree.flatten(template)
    arrays = serialization.msgpack_restore((path / "state.msgpack").read_bytes())
    for ref, array in zip(leaves, arrays, strict=True):
        if ref.shape != array.shape or ref.dtype != array.dtype:
            raise ValueError(f"Checkpoint layout mismatch in {path}")
    return jax.tree.unflatten(tree, jax.device_put(arrays))


def pilot(state, update, predict, batch, path):
    """Exercise a full training batch, save, reload and replay a nonzero-rate update."""
    after, first = update(state, *batch)
    with TemporaryDirectory(dir=path) as directory:
        save(Path(directory), after)
        resumed = restore(Path(directory), after)
    if state_sha256(after) != state_sha256(resumed):
        raise ValueError("Checkpoint round-trip changed training state")
    next_state, direct = update(after, *batch)
    replay, repeated = update(resumed, *batch)
    np.testing.assert_allclose(direct, repeated, atol=1e-6, rtol=1e-5)
    left, right = predict(next_state.params, batch[0]), predict(replay.params, batch[0])
    np.testing.assert_allclose(left, right, atol=1e-5, rtol=1e-4)
    if not np.isfinite([np.asarray(first), np.asarray(direct)]).all() or not np.isfinite(left).all():
        raise FloatingPointError("Pilot failed numerical checks")
    return {"status": "passed", "checkpoint_roundtrip": "exact", "resume_prediction_max_abs":
            float(np.max(np.abs(np.asarray(left) - np.asarray(right)))), "pilot_loss": float(direct[0])}


def best_row(rows):
    return min(rows, key=lambda row: row["val_mse"])


def commit_epoch(run, state, rows):
    """Publish a completed epoch before deleting any superseded restart point."""
    last = rows[-1]["step"]
    best = best_row(rows)["step"]
    folder = run / "checkpoints"
    save(folder / str(last), state)
    _write_text_atomic(run / "metrics.jsonl", "".join(
        json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows))
    prune(folder, {str(last), str(best)})


def prune(folder, keep):
    for path in folder.iterdir():
        if path.name.isdigit() and path.name not in keep:
            shutil.rmtree(path)
