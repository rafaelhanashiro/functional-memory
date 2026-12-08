"""Evaluate trained LDS checkpoints for excess MSE above rQx_t, linearity R^2, and OLS relative Frobenius error."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from experiments.bottom_up.continuous_model import create_continuous_state
from experiments.bottom_up.continuous_tasks import LDS_R_MAX, LDS_R_MIN, _sample_orthogonal
from experiments.bottom_up.run_continuous_icl import _load_pytree_npz
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.training.metrics import write_json_atomic

EVAL_SEED = 900_001  # Matches build_eval_suite("lds") ID split exactly.


def sample_lds_eval_with_oracle(seq_len: int, num_sequences: int = 256) -> dict[str, np.ndarray]:
    keys = jax.random.split(jax.random.PRNGKey(EVAL_SEED), 6)
    q = _sample_orthogonal(keys[0], num_sequences, 8)
    r = jax.random.uniform(keys[3], (num_sequences,), minval=LDS_R_MIN, maxval=LDS_R_MAX, dtype=jnp.float32)
    noise_std = jnp.sqrt(jnp.maximum(1.0 - r * r, 1e-6))
    x0 = jax.random.normal(keys[4], (num_sequences, 8), dtype=jnp.float32)
    eps = jax.random.normal(keys[5], (seq_len, num_sequences, 8), dtype=jnp.float32) * noise_std[None, :, None]

    def step_fn(x_prev, w_t):
        oracle_next = r[:, None] * jnp.einsum("bij,bj->bi", q, x_prev)
        x_next = oracle_next + w_t
        return x_next, (x_next, oracle_next)

    _, (xs_next, oracles_next) = jax.lax.scan(step_fn, x0, eps)
    targets = np.asarray(jnp.swapaxes(xs_next, 0, 1), dtype=np.float64)
    oracles = np.asarray(jnp.swapaxes(oracles_next, 0, 1), dtype=np.float64)
    inputs = np.concatenate([np.asarray(x0, dtype=np.float64)[:, None, :], targets[:, :-1, :]], axis=1)
    a_true = np.asarray(r, dtype=np.float64)[:, None, None] * np.asarray(q, dtype=np.float64)
    return {
        "inputs": inputs,
        "targets": targets,
        "oracles": oracles,
        "a_true": a_true,
    }


def evaluate_run(run_dir: Path, split: dict[str, np.ndarray], *, last_k: int = 32) -> dict:
    root = run_dir.parents[3]
    cfg = load_config(run_dir / "config.yaml")
    rec = json.loads((run_dir / "record.json").read_text())
    if rec["status"] != "complete":
        raise ValueError(f"Expected complete run, got {rec['status']!r} for {run_dir.name}")
    ckpt_dir = root / rec["selected_checkpoint"]["path"]
    state = create_continuous_state(cfg, input_dim=8, output_dim=8)
    params = _load_pytree_npz(ckpt_dir / "params.npz", state.params)
    model = nnx.merge(state.graphdef, params)

    @jax.jit
    def forward(x_batch):
        return model(x_batch, deterministic=True).astype(jnp.float32)

    inputs = split["inputs"]
    targets = split["targets"]
    oracles = split["oracles"]
    a_true = split["a_true"]
    num_seq, seq_len, _ = inputs.shape
    half = seq_len // 2
    batch_size = 64 if seq_len <= 256 else 32

    preds_chunks = []
    for off in range(0, num_seq, batch_size):
        xb = jnp.asarray(inputs[off : off + batch_size], dtype=jnp.float32)
        preds_chunks.append(np.asarray(forward(xb), dtype=np.float64))
    preds = np.concatenate(preds_chunks, axis=0)

    total_mse_late = float(np.mean((preds[:, half:] - targets[:, half:]) ** 2))
    excess_mse_late = float(np.mean((preds[:, half:] - oracles[:, half:]) ** 2))
    excess_mse_last32 = float(np.mean((preds[:, -last_k:] - oracles[:, -last_k:]) ** 2))
    oracle_mse_late = float(np.mean((targets[:, half:] - oracles[:, half:]) ** 2))

    r2_vals = []
    frob_vals = []
    for i in range(num_seq):
        xi = inputs[i, -last_k:]
        pi = preds[i, -last_k:]
        ai = np.linalg.lstsq(xi, pi, rcond=None)[0].T
        resid = pi - xi @ ai.T
        r2_vals.append(1.0 - np.sum(resid ** 2) / np.sum(pi ** 2))
        frob_vals.append(np.linalg.norm(ai - a_true[i]) / np.linalg.norm(a_true[i]))

    payload = {
        "run_id": run_dir.name,
        "checkpoint_step": int(rec["selected_checkpoint"]["step"]),
        "eval_seed": EVAL_SEED,
        "eval_sequences": int(num_seq),
        "sequence_length": int(seq_len),
        "ols_last_k": int(last_k),
        "total_mse_late": total_mse_late,
        "excess_mse_late": excess_mse_late,
        "excess_mse_last32": excess_mse_last32,
        "oracle_mse_late": oracle_mse_late,
        "linearity_r2": float(np.mean(r2_vals)),
        "rel_frob_error": float(np.mean(frob_vals)),
    }
    write_json_atomic(run_dir / "operator_eval.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--num-sequences", type=int, default=256)
    args = parser.parse_args()

    split_cache: dict[int, dict[str, np.ndarray]] = {}
    for run_dir in args.runs:
        run_dir = run_dir.resolve()
        cfg = load_config(run_dir / "config.yaml")
        seq_len = int(cfg.data.sequence_length)
        if seq_len not in split_cache:
            split_cache[seq_len] = sample_lds_eval_with_oracle(seq_len, num_sequences=args.num_sequences)
        res = evaluate_run(run_dir, split_cache[seq_len])
        print(
            f"{run_dir.name} T={seq_len:3d} exc={res['excess_mse_late']:.5f} "
            f"R2={res['linearity_r2']:.5f} frob={res['rel_frob_error']*100:5.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
