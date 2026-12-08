"""Train and evaluate scaled-down Transformer++ models on continuous LDS and ICL regression tasks."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shutil
import socket
import time

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import wandb

from experiments.bottom_up.continuous_model import (
    create_continuous_state,
    extract_attention_summary,
    parameter_count,
)
from experiments.bottom_up.continuous_tasks import (
    DATASET_NAME,
    TASK_SPECS,
    build_eval_suite,
    sample_batch,
)
from scaffolds.launch.frozen import changes, frozen_hash
from scaffolds.records import capture_artifacts, load_run, update_record
from scaffolds.transformer.configs import Config, load_config
from scaffolds.transformer.training.metrics import _write_text_atomic, write_json_atomic
from scaffolds.transformer.training.optim import make_learning_rate_schedule, make_optimizer

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "experiments/bottom_up"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _mechanism_label(config: Config) -> str:
    m = config.model
    if m.attention_degree is None:
        return "softmax" if m.attention_normalization else "exp"
    return "query" if m.attention_coefficient_conditioning == "query" else "static"


def _save_pytree_npz(path: Path, tree) -> None:
    leaves = jax.tree_util.tree_leaves(tree)
    arrays = {f"a{i}": np.asarray(leaf) for i, leaf in enumerate(leaves)}
    tmp = path.with_suffix(".tmp.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _load_pytree_npz(path: Path, template):
    leaves_t, treedef = jax.tree_util.tree_flatten(template)
    with np.load(path) as data:
        if len(data.files) != len(leaves_t):
            raise ValueError(f"Checkpoint {path} leaf count {len(data.files)} != template {len(leaves_t)}")
        loaded = [jnp.asarray(data[f"a{i}"], dtype=leaves_t[i].dtype) for i in range(len(leaves_t))]
    return jax.tree_util.tree_unflatten(treedef, loaded)


def save_checkpoint(directory: Path, *, step: int, params, opt_state=None, best_row: dict | None = None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _save_pytree_npz(directory / "params.npz", params)
    if opt_state is not None:
        _save_pytree_npz(directory / "opt_state.npz", opt_state)
    meta = {"step": int(step)}
    if best_row is not None:
        meta["best_step"] = int(best_row["step"])
        meta["best_val_mse_late"] = float(best_row["val_mse_late"])
    write_json_atomic(directory / "meta.json", meta)


def load_latest_checkpoint(directory: Path, params_template, opt_state_template):
    meta = json.loads((directory / "meta.json").read_text())
    params = _load_pytree_npz(directory / "params.npz", params_template)
    opt_state = _load_pytree_npz(directory / "opt_state.npz", opt_state_template)
    return int(meta["step"]), params, opt_state


def _masked_mse(preds: jax.Array, targets: jax.Array, mask: jax.Array) -> jax.Array:
    per_pos = jnp.mean((preds.astype(jnp.float32) - targets.astype(jnp.float32)) ** 2, axis=-1)
    denom = jnp.maximum(jnp.sum(mask), 1.0)
    return jnp.sum(per_pos * mask) / denom


def build_train_and_eval_fns(
    graphdef,
    tx: optax.GradientTransformation,
    task_name: str,
    batch_size: int,
    data_rng: jax.Array,
    *,
    seq_len: int | None = None,
):
    """Build JIT-compiled chunked scan trainer and batched evaluator."""
    spec = TASK_SPECS[task_name]
    train_len = spec.train_seq_len if seq_len is None else seq_len

    def loss_fn(params, inputs, targets, mask):
        model = nnx.merge(graphdef, params)
        preds = model(inputs, deterministic=True)
        return _masked_mse(preds, targets, mask)

    value_and_grad = jax.value_and_grad(loss_fn)

    @jax.jit
    def eval_batch(params, inputs, targets, mask, late_mask):
        model = nnx.merge(graphdef, params)
        preds = model(inputs, deterministic=True)
        per_pos = jnp.mean((preds.astype(jnp.float32) - targets.astype(jnp.float32)) ** 2, axis=-1)
        all_num = jnp.sum(per_pos * mask)
        all_den = jnp.sum(mask)
        late_num = jnp.sum(per_pos * late_mask)
        late_den = jnp.sum(late_mask)
        # Per-sequence late MSE for subtask breakdowns
        seq_late_num = jnp.sum(per_pos * late_mask, axis=-1)
        seq_late_den = jnp.maximum(jnp.sum(late_mask, axis=-1), 1.0)
        return all_num, all_den, late_num, late_den, seq_late_num / seq_late_den

    def make_chunk_fn(chunk_steps: int):
        @jax.jit
        def train_chunk(params, opt_state, start_step: jax.Array):
            def body(carry, offset):
                cur_params, cur_opt, failed, fail_step = carry
                step_idx = start_step + offset
                step_key = jax.random.fold_in(data_rng, step_idx)
                inputs, targets, mask, _ = sample_batch(
                    task_name, step_key, batch_size, seq_len=train_len, scale=1.0,
                )
                loss, grads = value_and_grad(cur_params, inputs, targets, mask)
                grad_norm = optax.tree.norm(grads)
                finite = jnp.isfinite(loss) & jnp.isfinite(grad_norm)
                updates, cand_opt = tx.update(grads, cur_opt, cur_params)
                cand_params = optax.apply_updates(cur_params, updates)
                # Also verify updated parameters remain finite
                params_finite = jax.tree_util.tree_reduce(
                    lambda a, b: a & b,
                    jax.tree_util.tree_map(lambda arr: jnp.all(jnp.isfinite(arr)), cand_params),
                    jnp.array(True),
                )
                ok = (~failed) & finite & params_finite
                new_params = jax.tree_util.tree_map(
                    lambda new, old: jnp.where(ok, new, old), cand_params, cur_params,
                )
                new_opt = jax.tree_util.tree_map(
                    lambda new, old: jnp.where(ok, new, old) if isinstance(new, jax.Array) else new,
                    cand_opt, cur_opt,
                )
                now_failed = failed | (~ok)
                new_fail_step = jnp.where((~failed) & (~ok), step_idx, fail_step)
                return (new_params, new_opt, now_failed, new_fail_step), (loss, grad_norm, ok)

            init_carry = (params, opt_state, jnp.array(False), jnp.array(-1, dtype=jnp.int32))
            (new_params, new_opt, failed, fail_step), (losses, grad_norms, oks) = jax.lax.scan(
                body, init_carry, jnp.arange(chunk_steps, dtype=jnp.int32),
            )
            return new_params, new_opt, failed, fail_step, losses, grad_norms, oks

        return train_chunk

    return make_chunk_fn, eval_batch


def evaluate_suite(
    eval_batch_fn,
    graphdef,
    params,
    config: Config,
    task_name: str,
    splits: dict[str, dict],
    eval_batch_size: int = 128,
) -> dict:
    spec = TASK_SPECS[task_name]
    metrics: dict = {}
    for split_name, data in splits.items():
        n = data["inputs"].shape[0]
        all_num = all_den = late_num = late_den = 0.0
        seq_late = []
        for offset in range(0, n, eval_batch_size):
            sl = slice(offset, offset + eval_batch_size)
            an, ad, ln, ld, sl_mse = eval_batch_fn(
                params, data["inputs"][sl], data["targets"][sl], data["mask"][sl], data["late_mask"][sl],
            )
            all_num += float(an)
            all_den += float(ad)
            late_num += float(ln)
            late_den += float(ld)
            seq_late.append(np.asarray(sl_mse, dtype=np.float64))
        seq_late_arr = np.concatenate(seq_late, axis=0)
        all_mse = all_num / max(all_den, 1.0)
        late_mse = late_num / max(late_den, 1.0)
        denom = float(data["late_target_second_moment"])
        if split_name == "id":
            metrics["val_mse_all"] = all_mse
            metrics["val_mse_late"] = late_mse
        elif split_name == "ood_length":
            metrics["ood_length_mse_all"] = all_mse
            metrics["ood_length_mse_late"] = late_mse
        elif split_name == "ood_scale":
            metrics["ood_scale_mse_late"] = late_mse
            metrics["ood_scale_norm_mse_late"] = late_mse / max(denom, 1e-12)
        if spec.subtask_names:
            sub = np.asarray(data["subtask_ids"], dtype=np.int32)
            for idx, sub_name in enumerate(spec.subtask_names):
                sel = sub == idx
                if np.any(sel):
                    val = float(seq_late_arr[sel].mean())
                    if split_name == "id":
                        metrics[f"val_mse_late_{sub_name}"] = val
                    elif split_name == "ood_length":
                        metrics[f"ood_length_mse_late_{sub_name}"] = val
                    elif split_name == "ood_scale":
                        # Subtask-specific normalization on late positions
                        tgt_sub = np.asarray(data["targets"], dtype=np.float64)[sel]
                        msk_sub = np.asarray(data["late_mask"], dtype=np.float64)[sel]
                        sub_denom = float(np.sum((tgt_sub ** 2).mean(axis=-1) * msk_sub) / np.sum(msk_sub))
                        metrics[f"ood_scale_norm_mse_late_{sub_name}"] = val / max(sub_denom, 1e-12)

    id_data = splits["id"]
    sample_n = min(128, int(id_data["inputs"].shape[0]))
    metrics["attention_summary"] = extract_attention_summary(
        graphdef,
        params,
        config.model,
        id_data["inputs"][:sample_n],
        id_data["late_mask"][:sample_n],
        subtask_ids=id_data["subtask_ids"][:sample_n] if spec.subtask_names else None,
        subtask_names=spec.subtask_names,
    )
    return metrics


def _mirror_wandb(run: Path, config: Config, runtime: dict, rows: list[dict], best: dict) -> str:
    task_name = config.data.dataset_config
    mech = _mechanism_label(config)
    identity = {
        "entity": config.train.wandb_entity,
        "project": config.train.wandb_project,
        "run_name": load_run(run)["label"],
        "run_id": run.name,
    }
    write_json_atomic(run / "wandb_run.json", identity)
    try:
        with wandb.init(
            entity=identity["entity"],
            project=identity["project"],
            id=run.name,
            resume="allow",
            name=identity["run_name"],
            group=config.train.wandb_group,
            mode=config.train.wandb_mode,
            dir=str(run),
            tags=[DATASET_NAME, task_name, mech, f"H{config.model.num_heads}", runtime["gpu_type"]],
            config={
                "task": task_name,
                "mechanism": mech,
                "num_heads": config.model.num_heads,
                "hidden_size": config.model.hidden_size,
                "num_layers": config.model.num_layers,
                "seed": config.train.seed,
                "total_steps": config.optim.total_steps,
                "learning_rate": config.optim.learning_rate,
            },
            settings=wandb.Settings(init_timeout=45),
        ) as tracker:
            next_step = tracker.step
            for row in rows:
                if row["step"] < next_step:
                    continue
                payload = {
                    k: v for k, v in row.items()
                    if isinstance(v, (int, float)) and k != "step"
                }
                tracker.log(payload, step=row["step"])
            last = rows[-1]
            tracker.summary.update({
                "terminal/val_mse_late": last["val_mse_late"],
                "terminal/ood_length_mse_late": last["ood_length_mse_late"],
                "terminal/ood_scale_norm_mse_late": last["ood_scale_norm_mse_late"],
                "best/val_mse_late": best["val_mse_late"],
                "best/step": best["step"],
            })
        return "synced"
    except Exception as error:
        print(f"W&B mirror warning: {type(error).__name__}: {error}", flush=True)
        return type(error).__name__


def run_training_loop(
    config: Config,
    *,
    run: Path | None = None,
    eval_sequences: int = 1024,
) -> tuple[list[dict], dict, dict, dict | None]:
    """Core training loop; returns (rows, best_row, eval_identity, failure_or_none)."""
    task_name = config.data.dataset_config
    if config.data.dataset_name != DATASET_NAME or task_name not in TASK_SPECS:
        raise ValueError(f"Unsupported continuous task: {config.data.dataset_name} / {task_name}")
    spec = TASK_SPECS[task_name]

    state = create_continuous_state(config, input_dim=spec.input_dim, output_dim=spec.output_dim)
    tx = make_optimizer(config)
    lr_schedule = make_learning_rate_schedule(config)
    data_rng = jax.random.fold_in(jax.random.PRNGKey(config.train.seed), 777)
    splits, eval_identity = build_eval_suite(
        task_name,
        num_sequences=eval_sequences,
        seq_len=config.data.sequence_length,
        max_seq_len=config.model.max_seq_len,
    )
    eval_identity["train_seed"] = config.train.seed
    eval_identity["batch_size"] = config.data.batch_size
    eval_identity["sequence_length"] = config.data.sequence_length
    eval_identity["total_steps"] = config.optim.total_steps

    params = state.params
    opt_state = state.opt_state
    current_step = 0
    rows: list[dict] = []
    best_row: dict | None = None

    latest_dir = run / "checkpoints" / "latest" if run is not None else None
    history_path = run / "metrics.jsonl" if run is not None else None
    if latest_dir is not None and (latest_dir / "meta.json").is_file() and history_path.is_file():
        current_step, params, opt_state = load_latest_checkpoint(latest_dir, params, opt_state)
        for line in history_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row["step"] <= current_step:
                    rows.append(row)
        if rows:
            best_row = min(rows, key=lambda r: (r["val_mse_late"], -r["step"]))
        print(f"Resumed {run.name} from step {current_step} (best_step={best_row['step'] if best_row else None})", flush=True)

    make_chunk_fn, eval_batch_fn = build_train_and_eval_fns(
        state.graphdef, tx, task_name, config.data.batch_size, data_rng,
        seq_len=config.data.sequence_length,
    )
    eval_bs = 128 if config.data.sequence_length <= 128 else 64
    chunk_cache: dict[int, object] = {}

    t0 = time.perf_counter()
    if current_step == 0:
        eval_metrics = evaluate_suite(
            eval_batch_fn, state.graphdef, params, config, task_name, splits, eval_batch_size=eval_bs,
        )
        row0 = {
            "step": 0,
            "train_mse": float(eval_metrics["val_mse_all"]),
            "grad_norm_mean": 0.0,
            "grad_norm_max": 0.0,
            "learning_rate": float(lr_schedule(0)),
            "elapsed_seconds": time.perf_counter() - t0,
            **eval_metrics,
        }
        rows.append(row0)
        best_row = row0
        if run is not None:
            save_checkpoint(run / "checkpoints" / "0", step=0, params=params, best_row=best_row)
            _write_text_atomic(history_path, json.dumps(row0, sort_keys=True, allow_nan=False) + "\n")
        print(
            f"step=00000 val_late={row0['val_mse_late']:.5f} ood_len={row0['ood_length_mse_late']:.5f} "
            f"ood_scl={row0['ood_scale_norm_mse_late']:.5f}",
            flush=True,
        )

    total_steps = config.optim.total_steps
    eval_every = config.train.eval_every
    ckpt_every = config.train.ckpt_every
    best_step_saved = int(best_row["step"]) if best_row is not None else 0

    while current_step < total_steps:
        chunk_steps = min(eval_every, total_steps - current_step)
        if chunk_steps not in chunk_cache:
            chunk_cache[chunk_steps] = make_chunk_fn(chunk_steps)
        train_chunk = chunk_cache[chunk_steps]
        params, opt_state, failed, fail_step, losses, grad_norms, oks = train_chunk(
            params, opt_state, jnp.array(current_step, dtype=jnp.int32),
        )
        failed_b = bool(failed)
        if failed_b:
            fstep = int(fail_step)
            valid_n = int(np.sum(np.asarray(oks)))
            failure = {
                "status": "numerical_failure",
                "step": fstep,
                "last_valid_step": max(current_step, fstep - 1),
                "chunk_valid_steps": valid_n,
                "last_valid_row": rows[-1] if rows else None,
            }
            print(f"NUMERICAL FAILURE at step {fstep}", flush=True)
            return rows, best_row, eval_identity, failure

        current_step += chunk_steps
        losses_np = np.asarray(losses, dtype=np.float64)
        gnorms_np = np.asarray(grad_norms, dtype=np.float64)
        eval_metrics = evaluate_suite(
            eval_batch_fn, state.graphdef, params, config, task_name, splits, eval_batch_size=eval_bs,
        )
        if not math.isfinite(eval_metrics["val_mse_late"]) or not math.isfinite(eval_metrics["val_mse_all"]):
            failure = {
                "status": "numerical_failure",
                "step": current_step,
                "last_valid_step": current_step - chunk_steps,
                "reason": "nonfinite_eval_mse",
                "last_valid_row": rows[-1] if rows else None,
            }
            print(f"NUMERICAL FAILURE in eval at step {current_step}", flush=True)
            return rows, best_row, eval_identity, failure

        row = {
            "step": current_step,
            "train_mse": float(losses_np[-min(50, len(losses_np)):].mean()),
            "grad_norm_mean": float(gnorms_np.mean()),
            "grad_norm_max": float(gnorms_np.max()),
            "learning_rate": float(lr_schedule(current_step)),
            "elapsed_seconds": time.perf_counter() - t0,
            **eval_metrics,
        }
        rows.append(row)
        improved = best_row is None or (row["val_mse_late"] <= best_row["val_mse_late"])
        if improved:
            old_best_step = best_step_saved
            best_row = row
            best_step_saved = current_step
            if run is not None:
                save_checkpoint(run / "checkpoints" / str(current_step), step=current_step, params=params, best_row=best_row)
                if old_best_step != current_step:
                    old_dir = run / "checkpoints" / str(old_best_step)
                    if old_dir.exists():
                        shutil.rmtree(old_dir)
        if run is not None:
            _write_text_atomic(
                history_path,
                "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows),
            )
            if current_step % ckpt_every == 0 or current_step == total_steps:
                save_checkpoint(latest_dir, step=current_step, params=params, opt_state=opt_state, best_row=best_row)

        print(
            f"step={current_step:05d} train={row['train_mse']:.5f} val_late={row['val_mse_late']:.5f} "
            f"ood_len={row['ood_length_mse_late']:.5f} ood_scl={row['ood_scale_norm_mse_late']:.5f} "
            f"gnorm={row['grad_norm_mean']:.3f}/{row['grad_norm_max']:.3f} t={row['elapsed_seconds']:.1f}s",
            flush=True,
        )

    return rows, best_row, eval_identity, None


def execute(run: Path, launch_commit: str) -> None:
    if run.parent != STUDY / "runs":
        raise ValueError(f"Run must live under {STUDY / 'runs'}, got {run}")
    changed = changes(ROOT, launch_commit, "bottom_up", "transformer")
    if changed:
        raise RuntimeError(f"Frozen execution set differs from launch commit: {changed}")
    record = load_run(run)
    config_path = run / "config.yaml"
    if hashlib.sha256(config_path.read_bytes()).hexdigest() != record["config"]["sha256"]:
        raise ValueError("Allocated recipe checksum differs")
    config = load_config(config_path)
    if (ROOT / config.train.workdir).resolve() != run or (ROOT / config.train.checkpoint_dir).resolve() != run / "checkpoints":
        raise ValueError("Recipe workdir/checkpoint_dir must match allocated run directory")
    if os.environ.get("CONTINUOUS_ICL_TESTED") != "1":
        raise RuntimeError("Allocation must pass continuous ICL unit tests before training")

    devices = jax.local_devices()
    if len(devices) != 1 or devices[0].platform != "gpu":
        raise RuntimeError(f"Expected 1 GPU, received {devices}")
    device = devices[0]
    runtime = {
        "backend": jax.default_backend(),
        "gpu_type": device.device_kind,
        "gpu_count": len(devices),
        "node": socket.gethostname(),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION", "unknown"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "slurm_restart_count": os.environ.get("SLURM_RESTART_COUNT", "0"),
        "cuda_environment": os.environ.get("TRANSFORMER_CUDA_ENVIRONMENT", "unknown"),
        "versions": {dist: version(dist) for dist in ("jax", "jaxlib", "flax", "optax", "numpy", "wandb")},
        "dependency_lock_sha256": hashlib.sha256((ROOT / "scaffolds/transformer/uv.lock").read_bytes()).hexdigest(),
    }
    attempt = {"launch_commit": launch_commit, "started_utc": utc_now(), **runtime}
    attempts = [*record.get("attempts", []), attempt]
    if record.get("status") == "complete":
        attempt.update(exit_code=0, finished_utc=utc_now(), already_complete=True)
        update_record(run, {"attempts": attempts})
        return

    task_name = config.data.dataset_config
    spec = TASK_SPECS[task_name]
    mech = _mechanism_label(config)
    frozen = frozen_hash(ROOT, launch_commit, "bottom_up", "transformer")
    update_record(run, {
        "status": "running",
        "home_cluster": "kennel",
        "attempts": attempts,
        "seed": config.train.seed,
        "source_commit": launch_commit,
        "frozen_execution_sha256": frozen,
        "acceptance": {"status": "passed", "checks": ["continuous_icl unit tests in GPU allocation"]},
        "runtime": runtime,
        "log_path": str(run / "training.log"),
        "wandb_run_id": run.name,
    })

    try:
        rows, best, eval_identity, failure = run_training_loop(config, run=run)
        tmp_state = create_continuous_state(config, input_dim=spec.input_dim, output_dim=spec.output_dim)
        pcount = parameter_count(tmp_state.params)
        write_json_atomic(run / "data_identity.json", eval_identity)
        write_json_atomic(run / "metadata.json", {
            "dataset_name": DATASET_NAME,
            "task": task_name,
            "mechanism": mech,
            "num_layers": config.model.num_layers,
            "num_heads": config.model.num_heads,
            "hidden_size": config.model.hidden_size,
            "qk_head_dim": config.model.qk_head_dim,
            "value_head_dim": config.model.value_head_dim,
            "parameter_count": pcount,
            "seed": config.train.seed,
            "source_commit": launch_commit,
            "runtime": runtime,
        })

        # Always prune checkpoints/latest on exit
        latest_dir = run / "checkpoints" / "latest"
        if latest_dir.exists():
            shutil.rmtree(latest_dir)

        if failure is not None:
            fail_path = run / f"numerical_failure_step_{failure['step']}.json"
            write_json_atomic(fail_path, failure)
            # Clean any leftover completion.json just in case
            comp = run / "completion.json"
            if comp.exists():
                comp.unlink()
            descriptors = capture_artifacts(run)
            attempt.update(exit_code=0, finished_utc=utc_now(), numerical_failure_step=failure["step"])
            update_record(run, {
                "status": "numerical_failure",
                "attempts": attempts,
                "numerical_failure": failure,
                **descriptors,
            })
            return

        # Clean any superseded numerical failure file if resumed cleanly
        for stale in run.glob("numerical_failure_step_*.json"):
            stale.unlink()

        best_ckpt = run / "checkpoints" / str(best["step"])
        # Ensure only best_ckpt remains under checkpoints/
        for child in (run / "checkpoints").iterdir():
            if child != best_ckpt:
                shutil.rmtree(child)
        write_json_atomic(run / "best_validation.json", {
            "selection_rule": "lowest_val_mse_late_latest_on_tie",
            **best,
        })
        last = rows[-1]
        mirror_status = _mirror_wandb(run, config, runtime, rows, best)
        completion = {"status": "complete", **last}
        write_json_atomic(run / "completion.json", completion)
        descriptors = capture_artifacts(run, best_ckpt)
        descriptors["selected_checkpoint"].update(step=int(best["step"]), role="validation_best")
        attempt.update(exit_code=0, finished_utc=utc_now())
        update_record(run, {
            "status": "complete",
            "attempts": attempts,
            "terminal": completion,
            "wandb_mirror_status": mirror_status,
            **descriptors,
        })
        print(
            f"COMPLETE {run.name} task={task_name} mech={mech} H={config.model.num_heads} seed={config.train.seed} "
            f"best_val_late={best['val_mse_late']:.5f}@{best['step']} terminal_val_late={last['val_mse_late']:.5f} "
            f"ood_len={best['ood_length_mse_late']:.5f} ood_scl={best['ood_scale_norm_mse_late']:.5f}",
            flush=True,
        )
    except Exception as error:
        attempt.update(exit_code=1, finished_utc=utc_now(), error_type=type(error).__name__)
        update_record(run, {"attempts": attempts, "status": "failed"})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("launch_commit")
    args = parser.parse_args()
    execute(args.run.resolve(), args.launch_commit)


if __name__ == "__main__":
    main()
