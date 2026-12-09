"""Evaluate trained mixed_poly_ds checkpoints for exact noiseless excess MSE (overall and per degree)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from experiments.bottom_up.continuous_model import create_continuous_state
from experiments.bottom_up.continuous_tasks import LDS_R_MAX, LDS_R_MIN
from experiments.bottom_up.run_continuous_icl import _load_pytree_npz
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.training.metrics import write_json_atomic

EVAL_SEED = 900_601  # Matches build_eval_suite("mixed_poly_ds") ID split exactly (TASK_ORDER index 6).


def sample_mixed_poly_eval_with_oracle(seq_len: int, num_sequences: int = 256) -> dict[str, np.ndarray]:
    dim = 4
    keys = jax.random.split(jax.random.PRNGKey(EVAL_SEED), 5)
    w = jax.random.normal(keys[0], (num_sequences, dim, dim), dtype=jnp.float32)
    w = w / jnp.maximum(jnp.linalg.norm(w, axis=-1, keepdims=True), 1e-8)
    r = jax.random.uniform(keys[1], (num_sequences,), minval=LDS_R_MIN, maxval=LDS_R_MAX, dtype=jnp.float32)
    noise_std = jnp.sqrt(jnp.maximum(1.0 - r * r, 1e-6))
    x0 = jax.random.normal(keys[2], (num_sequences, dim), dtype=jnp.float32)
    eps = jax.random.normal(keys[3], (seq_len, num_sequences, dim), dtype=jnp.float32) * noise_std[None, :, None]
    subtask_ids = jax.random.randint(keys[4], (num_sequences,), 0, 3, dtype=jnp.int32)

    def step_fn(x_prev, w_t):
        xh = x_prev / jnp.maximum(jnp.linalg.norm(x_prev, axis=-1, keepdims=True), 1e-8)
        z = jnp.einsum("bki,bi->bk", w, xh)
        f1 = 2.0 * z
        f2 = 4.0 * z * z - 1.0
        f3 = 8.0 * z * z * z - 4.0 * z
        f = jnp.where((subtask_ids == 0)[:, None], f1, jnp.where((subtask_ids == 1)[:, None], f2, f3))
        oracle_next = r[:, None] * f
        x_next = oracle_next + w_t
        return x_next, (x_next, oracle_next)

    _, (xs_next, oracles_next) = jax.lax.scan(step_fn, x0, eps)
    targets = np.asarray(jnp.swapaxes(xs_next, 0, 1), dtype=np.float64)
    oracles = np.asarray(jnp.swapaxes(oracles_next, 0, 1), dtype=np.float64)
    inputs = np.concatenate([np.asarray(x0, dtype=np.float64)[:, None, :], targets[:, :-1, :]], axis=1)
    return {
        "inputs": inputs,
        "targets": targets,
        "oracles": oracles,
        "subtask_ids": np.asarray(subtask_ids, dtype=np.int32),
    }


def compute_mixed_poly_metrics(preds: np.ndarray, split: dict[str, np.ndarray]) -> dict[str, float]:
    targets = split["targets"]
    oracles = split["oracles"]
    sub = split["subtask_ids"]
    half = targets.shape[1] // 2

    total_sq = np.mean((preds[:, half:] - targets[:, half:]) ** 2, axis=(1, 2))
    excess_sq = np.mean((preds[:, half:] - oracles[:, half:]) ** 2, axis=(1, 2))
    oracle_sq = np.mean((targets[:, half:] - oracles[:, half:]) ** 2, axis=(1, 2))

    out: dict[str, float] = {
        "total_mse_late": float(np.mean(total_sq)),
        "excess_mse_late": float(np.mean(excess_sq)),
        "oracle_mse_late": float(np.mean(oracle_sq)),
    }
    for idx, name in enumerate(("deg1", "deg2", "deg3")):
        mask = sub == idx
        out[f"total_mse_late_{name}"] = float(np.mean(total_sq[mask]))
        out[f"excess_mse_late_{name}"] = float(np.mean(excess_sq[mask]))
    return out


def evaluate_run(run_dir: Path, split: dict[str, np.ndarray]) -> dict:
    root = run_dir.parents[3]
    cfg = load_config(run_dir / "config.yaml")
    if str(cfg.data.dataset_config) != "mixed_poly_ds":
        raise ValueError(f"Expected mixed_poly_ds run, got {cfg.data.dataset_config!r} for {run_dir.name}")
    rec = json.loads((run_dir / "record.json").read_text())
    if rec["status"] != "complete":
        raise ValueError(f"Expected complete run, got {rec['status']!r} for {run_dir.name}")
    ckpt_dir = root / rec["selected_checkpoint"]["path"]
    state = create_continuous_state(cfg, input_dim=4, output_dim=4)
    params = _load_pytree_npz(ckpt_dir / "params.npz", state.params)
    model = nnx.merge(state.graphdef, params)

    inputs = split["inputs"]
    preds = []
    batch = 32
    for offset in range(0, inputs.shape[0], batch):
        xb = jnp.asarray(inputs[offset : offset + batch], dtype=jnp.float32)
        preds.append(np.asarray(model(xb, deterministic=True), dtype=np.float64))
    pred_arr = np.concatenate(preds, axis=0)

    metrics = compute_mixed_poly_metrics(pred_arr, split)
    payload = {
        "run_id": run_dir.name,
        "task": "mixed_poly_ds",
        "eval_seed": EVAL_SEED,
        "num_sequences": int(inputs.shape[0]),
        "sequence_length": int(inputs.shape[1]),
        "checkpoint_step": int(rec["selected_checkpoint"]["step"]),
        **metrics,
    }
    write_json_atomic(run_dir / "oracle_eval.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate exact noiseless excess MSE for mixed_poly_ds runs.")
    parser.add_argument("runs", nargs="+", type=Path, help="Run directories under experiments/bottom_up/runs/")
    parser.add_argument("--num-sequences", type=int, default=256)
    args = parser.parse_args()

    splits_by_len: dict[int, dict[str, np.ndarray]] = {}
    for run_dir in args.runs:
        run_dir = run_dir.resolve()
        cfg = load_config(run_dir / "config.yaml")
        seq_len = int(cfg.data.sequence_length)
        if seq_len not in splits_by_len:
            splits_by_len[seq_len] = sample_mixed_poly_eval_with_oracle(seq_len, args.num_sequences)
        res = evaluate_run(run_dir, splits_by_len[seq_len])
        print(
            f"{run_dir.name} T={seq_len:3d} exc={res['excess_mse_late']:.5f} "
            f"(d1={res['excess_mse_late_deg1']:.4f} d2={res['excess_mse_late_deg2']:.4f} "
            f"d3={res['excess_mse_late_deg3']:.4f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
