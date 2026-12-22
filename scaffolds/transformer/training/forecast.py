"""Continuous forecasting updates, checkpointing and pilot acceptance."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from flax import serialization
import jax
import numpy as np

from scaffolds.transformer.training.checkpointing import state_sha256
from scaffolds.transformer.training.metrics import _write_text_atomic
from scaffolds.transformer.training.numerics import update_numerics


def forecast_backend(config):
    """Require explicit full B1 on a supported device, including on resume."""
    if config.model.attention_b1 == "none":
        return config.model.attention_backend
    from scaffolds.transformer.attention.backends.selection import resolve_config_backend

    resolve_config_backend(config)
    if config.model.attention_backend != "fused" or config.model.attention_b1 != "full":
        raise ValueError("B1 forecasting requires the fused full model")
    return config.model.attention_backend


def forecast_runtime(config):
    backend = forecast_backend(config)
    details = {"attention_backend": backend}
    if config.model.attention_b1 == "full":
        from scaffolds.transformer.attention.b1 import FORECAST_PRECISION

        details.update(attention_implementation="triton_b1", attention_b1_dot_precision=FORECAST_PRECISION)
    return details


def mechanism(model):
    if getattr(model, "attention_b1", "none") == "full":
        return "b1"
    if model.attention_degree is None:
        return "softmax" if model.attention_normalization else "exp"
    return model.attention_coefficient_conditioning


def make_update(loss):
    """Adapt a pure masked forecasting objective to the shared TrainState."""
    @jax.jit
    def update(state, *batch):
        value, grads = jax.value_and_grad(loss)(state.params, *batch)
        updated = state.apply_gradients(grads=grads)
        return updated, update_numerics(grads, updated.params, value)

    return update


def predictions(predict, params, x, batch_size):
    out = []
    for start in range(0, len(x), batch_size):
        part = x[start:start + batch_size]
        padded = np.pad(part, ((0, batch_size - len(part)), (0, 0)), mode="edge")
        out.append(predict(params, padded))
    return np.concatenate(jax.device_get(out))[:len(x)]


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
