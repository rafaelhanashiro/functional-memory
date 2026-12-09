"""Deterministic continuous state-tracking (LDS) and in-context regression task generators."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import jax
import jax.numpy as jnp
import numpy as np

DATASET_NAME = "continuous_icl_lds_v1"

# Exact Monte Carlo constants for spherical RBF:
# k_m(x) = exp(3 * <x / ||x||, c_m>), c_m ~ Unif(S^7), M = 8, alpha_{km} ~ N(0, 1).
# Verified over 500k draws so E[y] = 0, Var(y) = 1.000 per coordinate.
RBF_BETA = 3.0
RBF_CENTERS = 8
RBF_MEAN = 1.70763837
RBF_STD = 5.50851820

LDS_R_MIN = 0.96
LDS_R_MAX = 0.995
ICL_NOISE_STD = 0.05


@dataclass(frozen=True)
class TaskSpec:
    name: str
    family: str  # "lds" or "icl"
    input_dim: int
    output_dim: int
    train_seq_len: int
    ood_seq_len: int
    late_start: int
    ood_late_start: int
    subtask_names: tuple[str, ...] = ()


TASK_SPECS: dict[str, TaskSpec] = {
    "lds": TaskSpec(
        name="lds", family="lds", input_dim=8, output_dim=8,
        train_seq_len=64, ood_seq_len=128, late_start=32, ood_late_start=64,
    ),
    "switching_lds": TaskSpec(
        name="switching_lds", family="lds", input_dim=8, output_dim=8,
        train_seq_len=64, ood_seq_len=128, late_start=32, ood_late_start=64,
    ),
    "icl_linear": TaskSpec(
        name="icl_linear", family="icl", input_dim=13, output_dim=4,
        train_seq_len=64, ood_seq_len=128, late_start=32, ood_late_start=64,
    ),
    "icl_quadratic": TaskSpec(
        name="icl_quadratic", family="icl", input_dim=13, output_dim=4,
        train_seq_len=64, ood_seq_len=128, late_start=32, ood_late_start=64,
    ),
    "icl_rbf": TaskSpec(
        name="icl_rbf", family="icl", input_dim=13, output_dim=4,
        train_seq_len=64, ood_seq_len=128, late_start=32, ood_late_start=64,
    ),
    "icl_mixed": TaskSpec(
        name="icl_mixed", family="icl", input_dim=13, output_dim=4,
        train_seq_len=64, ood_seq_len=128, late_start=32, ood_late_start=64,
        subtask_names=("linear", "quadratic", "rbf"),
    ),
    "mixed_poly_ds": TaskSpec(
        name="mixed_poly_ds", family="lds", input_dim=4, output_dim=4,
        train_seq_len=64, ood_seq_len=128, late_start=32, ood_late_start=64,
        subtask_names=("deg1", "deg2", "deg3"),
    ),
}

TASK_ORDER = tuple(TASK_SPECS.keys())


def _sample_orthogonal(key: jax.Array, batch_size: int, dim: int) -> jax.Array:
    """Draw Haar-random orthogonal matrices Q in O(dim) via sign-corrected QR."""
    g = jax.random.normal(key, (batch_size, dim, dim), dtype=jnp.float32)
    q, r = jnp.linalg.qr(g)
    diag = jnp.diagonal(r, axis1=-2, axis2=-1)
    signs = jnp.where(diag >= 0.0, 1.0, -1.0)
    return q * signs[:, None, :]


def _sample_lds(key: jax.Array, batch_size: int, seq_len: int, scale: float, *, switching: bool):
    """Stationary orthogonal-spectrum LDS (or switching LDS) with per-coord variance = scale^2."""
    dim = 8
    keys = jax.random.split(key, 6)
    q_pos = _sample_orthogonal(keys[0], batch_size, dim)
    q_neg = _sample_orthogonal(keys[1], batch_size, dim) if switching else q_pos
    u = jax.random.normal(keys[2], (batch_size, dim), dtype=jnp.float32)
    u = u / jnp.maximum(jnp.linalg.norm(u, axis=-1, keepdims=True), 1e-8)
    r = jax.random.uniform(keys[3], (batch_size,), minval=LDS_R_MIN, maxval=LDS_R_MAX, dtype=jnp.float32)
    noise_std = jnp.sqrt(jnp.maximum(1.0 - r * r, 1e-6)) * scale

    x0 = jax.random.normal(keys[4], (batch_size, dim), dtype=jnp.float32) * scale
    eps = jax.random.normal(keys[5], (seq_len, batch_size, dim), dtype=jnp.float32) * noise_std[None, :, None]

    def step_fn(x_prev, w_t):
        next_pos = jnp.einsum("bij,bj->bi", q_pos, x_prev)
        if switching:
            next_neg = jnp.einsum("bij,bj->bi", q_neg, x_prev)
            side = jnp.einsum("bi,bi->b", u, x_prev) >= 0.0
            rot = jnp.where(side[:, None], next_pos, next_neg)
        else:
            rot = next_pos
        x_next = r[:, None] * rot + w_t
        return x_next, x_next

    _, xs_next = jax.lax.scan(step_fn, x0, eps)  # (T, B, D)
    xs_next = jnp.swapaxes(xs_next, 0, 1)  # (B, T, D)
    inputs = jnp.concatenate([x0[:, None, :], xs_next[:, :-1, :]], axis=1)
    targets = xs_next
    mask = jnp.ones((batch_size, seq_len), dtype=jnp.float32)
    subtask_ids = jnp.zeros((batch_size,), dtype=jnp.int32)
    return inputs, targets, mask, subtask_ids


def _sample_mixed_poly_ds(key: jax.Array, batch_size: int, seq_len: int, scale: float):
    """Per-sequence mixed-degree Chebyshev dynamical system on S^3 (D=4): k in {1, 2, 3}."""
    dim = 4
    keys = jax.random.split(key, 5)
    w = jax.random.normal(keys[0], (batch_size, dim, dim), dtype=jnp.float32)
    w = w / jnp.maximum(jnp.linalg.norm(w, axis=-1, keepdims=True), 1e-8)
    r = jax.random.uniform(keys[1], (batch_size,), minval=LDS_R_MIN, maxval=LDS_R_MAX, dtype=jnp.float32)
    noise_std = jnp.sqrt(jnp.maximum(1.0 - r * r, 1e-6)) * scale
    x0 = jax.random.normal(keys[2], (batch_size, dim), dtype=jnp.float32) * scale
    eps = jax.random.normal(keys[3], (seq_len, batch_size, dim), dtype=jnp.float32) * noise_std[None, :, None]
    subtask_ids = jax.random.randint(keys[4], (batch_size,), 0, 3, dtype=jnp.int32)

    def step_fn(x_prev, w_t):
        xh = x_prev / jnp.maximum(jnp.linalg.norm(x_prev, axis=-1, keepdims=True), 1e-8)
        z = jnp.einsum("bki,bi->bk", w, xh)
        f1 = 2.0 * z
        f2 = 4.0 * z * z - 1.0
        f3 = 8.0 * z * z * z - 4.0 * z
        f = jnp.where((subtask_ids == 0)[:, None], f1, jnp.where((subtask_ids == 1)[:, None], f2, f3))
        x_next = r[:, None] * (f * scale) + w_t
        return x_next, x_next

    _, xs_next = jax.lax.scan(step_fn, x0, eps)
    xs_next = jnp.swapaxes(xs_next, 0, 1)
    inputs = jnp.concatenate([x0[:, None, :], xs_next[:, :-1, :]], axis=1)
    targets = xs_next
    mask = jnp.ones((batch_size, seq_len), dtype=jnp.float32)
    return inputs, targets, mask, subtask_ids


def _pack_icl_pairs(x: jax.Array, y: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pack n (x_i, y_i) pairs into 2n tokens: even=[x_i, 0, 0] (predict y_i), odd=[x_i, y_i, 1]."""
    batch_size, n_pairs, d_x = x.shape
    d_y = y.shape[-1]
    zeros_y = jnp.zeros_like(y)
    flag_q = jnp.zeros((batch_size, n_pairs, 1), dtype=jnp.float32)
    flag_a = jnp.ones((batch_size, n_pairs, 1), dtype=jnp.float32)
    q_tok = jnp.concatenate([x, zeros_y, flag_q], axis=-1)
    a_tok = jnp.concatenate([x, y, flag_a], axis=-1)
    inputs = jnp.stack([q_tok, a_tok], axis=2).reshape(batch_size, 2 * n_pairs, d_x + d_y + 1)
    targets = jnp.stack([y, zeros_y], axis=2).reshape(batch_size, 2 * n_pairs, d_y)
    mask = jnp.stack(
        [jnp.ones((batch_size, n_pairs), dtype=jnp.float32), jnp.zeros((batch_size, n_pairs), dtype=jnp.float32)],
        axis=2,
    ).reshape(batch_size, 2 * n_pairs)
    return inputs, targets, mask


def _icl_linear_targets(key: jax.Array, x: jax.Array) -> jax.Array:
    batch_size, _, d_x = x.shape
    d_y = 4
    w = jax.random.normal(key, (batch_size, d_y, d_x), dtype=jnp.float32) / jnp.sqrt(float(d_x))
    return jnp.einsum("bki,bni->bnk", w, x)


def _icl_quadratic_targets(key: jax.Array, x: jax.Array) -> jax.Array:
    batch_size, _, d_x = x.shape
    d_y = 4
    w = jax.random.normal(key, (batch_size, d_y, d_x), dtype=jnp.float32)
    w = w / jnp.maximum(jnp.linalg.norm(w, axis=-1, keepdims=True), 1e-8)
    z = jnp.einsum("bki,bni->bnk", w, x)
    return (z * z - 1.0) / jnp.sqrt(2.0)


def _icl_rbf_targets(key: jax.Array, x: jax.Array) -> jax.Array:
    batch_size, _, d_x = x.shape
    d_y = 4
    k1, k2 = jax.random.split(key)
    centers = jax.random.normal(k1, (batch_size, RBF_CENTERS, d_x), dtype=jnp.float32)
    centers = centers / jnp.maximum(jnp.linalg.norm(centers, axis=-1, keepdims=True), 1e-8)
    alpha = jax.random.normal(k2, (batch_size, d_y, RBF_CENTERS), dtype=jnp.float32)
    x_hat = x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    dots = jnp.einsum("bni,bmi->bnm", x_hat, centers)
    feats = jnp.exp(RBF_BETA * dots) - RBF_MEAN
    return jnp.einsum("bkm,bnm->bnk", alpha, feats) / RBF_STD


def _sample_icl(key: jax.Array, task_name: str, batch_size: int, seq_len: int, scale: float):
    if seq_len % 2 != 0:
        raise ValueError(f"ICL sequence length must be even, got {seq_len}")
    n_pairs = seq_len // 2
    d_x, d_y = 8, 4
    keys = jax.random.split(key, 6)
    x = jax.random.normal(keys[0], (batch_size, n_pairs, d_x), dtype=jnp.float32) * scale
    noise = jax.random.normal(keys[1], (batch_size, n_pairs, d_y), dtype=jnp.float32) * ICL_NOISE_STD

    if task_name == "icl_linear":
        y = _icl_linear_targets(keys[2], x) + noise
        subtask_ids = jnp.zeros((batch_size,), dtype=jnp.int32)
    elif task_name == "icl_quadratic":
        y = _icl_quadratic_targets(keys[2], x) + noise
        subtask_ids = jnp.ones((batch_size,), dtype=jnp.int32)
    elif task_name == "icl_rbf":
        y = _icl_rbf_targets(keys[2], x) + noise
        subtask_ids = jnp.full((batch_size,), 2, dtype=jnp.int32)
    elif task_name == "icl_mixed":
        y_lin = _icl_linear_targets(keys[2], x)
        y_quad = _icl_quadratic_targets(keys[3], x)
        y_rbf = _icl_rbf_targets(keys[4], x)
        subtask_ids = jax.random.randint(keys[5], (batch_size,), 0, 3, dtype=jnp.int32)
        y = jnp.where(
            subtask_ids[:, None, None] == 0,
            y_lin,
            jnp.where(subtask_ids[:, None, None] == 1, y_quad, y_rbf),
        ) + noise
    else:
        raise ValueError(f"Unknown ICL task {task_name!r}")

    inputs, targets, mask = _pack_icl_pairs(x, y)
    return inputs, targets, mask, subtask_ids


def sample_batch(
    task_name: str,
    key: jax.Array,
    batch_size: int,
    *,
    seq_len: int | None = None,
    scale: float = 1.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sample `(inputs, targets, mask, subtask_ids)` deterministically in JAX."""
    spec = TASK_SPECS[task_name]
    length = spec.train_seq_len if seq_len is None else seq_len
    if task_name == "lds":
        return _sample_lds(key, batch_size, length, scale, switching=False)
    if task_name == "switching_lds":
        return _sample_lds(key, batch_size, length, scale, switching=True)
    if task_name == "mixed_poly_ds":
        return _sample_mixed_poly_ds(key, batch_size, length, scale)
    return _sample_icl(key, task_name, batch_size, length, scale)


def build_eval_suite(
    task_name: str,
    num_sequences: int = 1024,
    *,
    seq_len: int | None = None,
    max_seq_len: int | None = None,
) -> tuple[dict[str, dict], dict]:
    """Build fixed deterministic ID, OOD-length, and OOD-scale evaluation splits + SHA256 identity."""
    spec = TASK_SPECS[task_name]
    base_seed = 900_000 + TASK_ORDER.index(task_name) * 100
    if seq_len is None or seq_len == spec.train_seq_len:
        id_len, id_late = spec.train_seq_len, spec.late_start
        ood_len, ood_late = spec.ood_seq_len, spec.ood_late_start
    else:
        id_len, id_late = seq_len, seq_len // 2
        ood_len = min(2 * seq_len, max_seq_len) if max_seq_len is not None else 2 * seq_len
        ood_late = ood_len // 2
    splits = {}
    fingerprints = {}
    configs = (
        ("id", id_len, 1.0, id_late, base_seed + 1),
        ("ood_length", ood_len, 1.0, ood_late, base_seed + 2),
        ("ood_scale", id_len, 2.0, id_late, base_seed + 3),
    )
    for split_name, seq_len, scale, late_start, seed in configs:
        inputs, targets, mask, subtask_ids = sample_batch(
            task_name, jax.random.PRNGKey(seed), num_sequences, seq_len=seq_len, scale=scale,
        )
        np_in = np.asarray(inputs, dtype=np.float32)
        np_tgt = np.asarray(targets, dtype=np.float32)
        np_mask = np.asarray(mask, dtype=np.float32)
        np_sub = np.asarray(subtask_ids, dtype=np.int32)
        late_mask = np_mask.copy()
        late_mask[:, :late_start] = 0.0
        # Exact target second moment on late positions for scale-normalized MSE (zero-predictor = 1.0).
        denom = float(np.sum((np_tgt ** 2).mean(axis=-1) * late_mask) / np.sum(late_mask))
        splits[split_name] = {
            "inputs": jnp.asarray(np_in),
            "targets": jnp.asarray(np_tgt),
            "mask": jnp.asarray(np_mask),
            "late_mask": jnp.asarray(late_mask),
            "subtask_ids": jnp.asarray(np_sub),
            "late_target_second_moment": denom,
        }
        h = hashlib.sha256()
        for arr in (np_in, np_tgt, np_mask, np_sub):
            h.update(arr.tobytes())
        fingerprints[split_name] = {
            "seed": seed,
            "sequences": num_sequences,
            "seq_len": seq_len,
            "scale": scale,
            "late_start": late_start,
            "late_target_second_moment": denom,
            "sha256": h.hexdigest(),
        }
    identity = {
        "dataset_name": DATASET_NAME,
        "task": task_name,
        "family": spec.family,
        "input_dim": spec.input_dim,
        "output_dim": spec.output_dim,
        "eval_splits": fingerprints,
    }
    return splits, identity
