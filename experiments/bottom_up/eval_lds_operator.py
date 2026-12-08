"""Evaluate trained LDS and switching-LDS checkpoints for excess MSE, linearity R^2, and OLS relative Frobenius error."""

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
EVAL_SEEDS = {
    "lds": 900_001,            # Matches build_eval_suite("lds") ID split exactly.
    "switching_lds": 900_101,  # Matches build_eval_suite("switching_lds") ID split exactly.
}


def sample_lds_eval_with_oracle(
    seq_len: int,
    num_sequences: int = 256,
    *,
    task: str = "lds",
) -> dict[str, np.ndarray]:
    if task not in EVAL_SEEDS:
        raise ValueError(f"Unsupported task {task!r}; expected one of {sorted(EVAL_SEEDS)}")
    switching = task == "switching_lds"
    eval_seed = EVAL_SEEDS[task]
    keys = jax.random.split(jax.random.PRNGKey(eval_seed), 6)
    q_pos = _sample_orthogonal(keys[0], num_sequences, 8)
    q_neg = _sample_orthogonal(keys[1], num_sequences, 8) if switching else q_pos
    u = jax.random.normal(keys[2], (num_sequences, 8), dtype=jnp.float32)
    u = u / jnp.maximum(jnp.linalg.norm(u, axis=-1, keepdims=True), 1e-8)
    r = jax.random.uniform(keys[3], (num_sequences,), minval=LDS_R_MIN, maxval=LDS_R_MAX, dtype=jnp.float32)
    noise_std = jnp.sqrt(jnp.maximum(1.0 - r * r, 1e-6))
    x0 = jax.random.normal(keys[4], (num_sequences, 8), dtype=jnp.float32)
    eps = jax.random.normal(keys[5], (seq_len, num_sequences, 8), dtype=jnp.float32) * noise_std[None, :, None]

    def step_fn(x_prev, w_t):
        next_pos = jnp.einsum("bij,bj->bi", q_pos, x_prev)
        if switching:
            next_neg = jnp.einsum("bij,bj->bi", q_neg, x_prev)
            side = jnp.einsum("bi,bi->b", u, x_prev) >= 0.0
            rot = jnp.where(side[:, None], next_pos, next_neg)
        else:
            rot = next_pos
            side = jnp.ones((num_sequences,), dtype=jnp.bool_)
        oracle_next = r[:, None] * rot
        x_next = oracle_next + w_t
        return x_next, (x_next, oracle_next, side)

    _, (xs_next, oracles_next, sides) = jax.lax.scan(step_fn, x0, eps)
    targets = np.asarray(jnp.swapaxes(xs_next, 0, 1), dtype=np.float64)
    oracles = np.asarray(jnp.swapaxes(oracles_next, 0, 1), dtype=np.float64)
    sides_arr = np.asarray(jnp.swapaxes(sides, 0, 1), dtype=np.bool_)
    inputs = np.concatenate([np.asarray(x0, dtype=np.float64)[:, None, :], targets[:, :-1, :]], axis=1)
    r_np = np.asarray(r, dtype=np.float64)[:, None, None]
    a_pos = r_np * np.asarray(q_pos, dtype=np.float64)
    a_neg = r_np * np.asarray(q_neg, dtype=np.float64)
    return {
        "inputs": inputs,
        "targets": targets,
        "oracles": oracles,
        "sides": sides_arr,
        "a_true": a_pos,
        "a_pos": a_pos,
        "a_neg": a_neg,
    }


def _fit_ols_metrics(xi: np.ndarray, pi: np.ndarray, a_target: np.ndarray) -> tuple[float, float]:
    ai = np.linalg.lstsq(xi, pi, rcond=None)[0].T
    resid = pi - xi @ ai.T
    r2 = float(1.0 - np.sum(resid ** 2) / np.sum(pi ** 2))
    frob = float(np.linalg.norm(ai - a_target) / np.linalg.norm(a_target))
    return r2, frob


def compute_operator_metrics(
    preds: np.ndarray,
    split: dict[str, np.ndarray],
    *,
    task: str,
    last_k: int = 32,
    min_regime_samples: int = 16,
) -> dict[str, float | int]:
    inputs = split["inputs"]
    targets = split["targets"]
    oracles = split["oracles"]
    num_seq, seq_len, _ = inputs.shape
    half = seq_len // 2

    total_mse_late = float(np.mean((preds[:, half:] - targets[:, half:]) ** 2))
    excess_mse_late = float(np.mean((preds[:, half:] - oracles[:, half:]) ** 2))
    excess_mse_last32 = float(np.mean((preds[:, -last_k:] - oracles[:, -last_k:]) ** 2))
    oracle_mse_late = float(np.mean((targets[:, half:] - oracles[:, half:]) ** 2))

    r2_vals: list[float] = []
    frob_vals: list[float] = []
    extra: dict[str, int] = {}
    if task == "lds":
        a_true = split["a_true"]
        for i in range(num_seq):
            r2, frob = _fit_ols_metrics(inputs[i, -last_k:], preds[i, -last_k:], a_true[i])
            r2_vals.append(r2)
            frob_vals.append(frob)
    elif task == "switching_lds":
        sides = split["sides"]
        a_pos = split["a_pos"]
        a_neg = split["a_neg"]
        for i in range(num_seq):
            for mask_side, a_target in ((sides[i, half:], a_pos[i]), (~sides[i, half:], a_neg[i])):
                idx = np.flatnonzero(mask_side) + half
                if len(idx) < min_regime_samples:
                    continue
                idx = idx[-last_k:]
                r2, frob = _fit_ols_metrics(inputs[i, idx], preds[i, idx], a_target)
                r2_vals.append(r2)
                frob_vals.append(frob)
        extra = {
            "ols_min_regime_samples": int(min_regime_samples),
            "ols_regimes_evaluated": len(r2_vals),
            "ols_regimes_total": int(2 * num_seq),
        }
    else:
        raise ValueError(f"Unsupported task {task!r}")

    return {
        "total_mse_late": total_mse_late,
        "excess_mse_late": excess_mse_late,
        "excess_mse_last32": excess_mse_last32,
        "oracle_mse_late": oracle_mse_late,
        "linearity_r2": float(np.mean(r2_vals)),
        "rel_frob_error": float(np.mean(frob_vals)),
        **extra,
    }


def evaluate_run(
    run_dir: Path,
    split: dict[str, np.ndarray],
    *,
    last_k: int = 32,
    min_regime_samples: int = 16,
) -> dict:
    root = run_dir.parents[3]
    cfg = load_config(run_dir / "config.yaml")
    task = str(cfg.data.dataset_config)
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
    num_seq, seq_len, _ = inputs.shape
    batch_size = 64 if seq_len <= 256 else 32

    preds_chunks = []
    for off in range(0, num_seq, batch_size):
        xb = jnp.asarray(inputs[off : off + batch_size], dtype=jnp.float32)
        preds_chunks.append(np.asarray(forward(xb), dtype=np.float64))
    preds = np.concatenate(preds_chunks, axis=0)

    metrics = compute_operator_metrics(
        preds, split, task=task, last_k=last_k, min_regime_samples=min_regime_samples,
    )
    payload = {
        "run_id": run_dir.name,
        "task": task,
        "checkpoint_step": int(rec["selected_checkpoint"]["step"]),
        "eval_seed": EVAL_SEEDS[task],
        "eval_sequences": int(num_seq),
        "sequence_length": int(seq_len),
        "ols_last_k": int(last_k),
        **metrics,
    }
    write_json_atomic(run_dir / "operator_eval.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--num-sequences", type=int, default=256)
    args = parser.parse_args()

    split_cache: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for run_dir in args.runs:
        run_dir = run_dir.resolve()
        cfg = load_config(run_dir / "config.yaml")
        task = str(cfg.data.dataset_config)
        seq_len = int(cfg.data.sequence_length)
        cache_key = (task, seq_len)
        if cache_key not in split_cache:
            split_cache[cache_key] = sample_lds_eval_with_oracle(
                seq_len, num_sequences=args.num_sequences, task=task,
            )
        res = evaluate_run(run_dir, split_cache[cache_key])
        print(
            f"{run_dir.name} {task:13s} T={seq_len:3d} exc={res['excess_mse_late']:.5f} "
            f"R2={res['linearity_r2']:.5f} frob={res['rel_frob_error']*100:5.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
