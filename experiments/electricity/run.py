"""Run one pooled forecasting comparison or the corresponding classical controls."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import time

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from experiments.electricity import baselines, data, forecast
from experiments.electricity.prepare import STUDY, ROOT
from scaffolds.launch.frozen import changes, frozen_hash
from scaffolds.records import capture_artifacts, load_run, load_study, update_record
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.models.architectures.continuous import create_continuous_state, parameter_count
from scaffolds.transformer.training import forecast as runtime
from scaffolds.transformer.training import tracking
from scaffolds.transformer.training.metrics import write_json_atomic
from scaffolds.transformer.training.optim import make_learning_rate_schedule


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(run, root, series, config, hardware):
    settings = config.data.dataset_config
    patch, objective = settings["patch"], settings["objective"]
    offset = settings.get("customer_offset", 0)
    ids = data.training_ids(settings["customers"], offset)
    sample = data.Sampler(series, ids, settings["context"])
    validation = data.panel(series, "validation", settings["selection_context"])
    seed, batch = config.train.seed, config.data.batch_size
    interval = config.train.eval_every
    blocks, remainder = divmod(config.optim.total_steps, interval)
    if remainder or not blocks:
        raise ValueError("Validation blocks do not cover the budget")
    constant = settings.get("constant_feature", False)
    state = create_continuous_state(config, input_dim=patch + int(constant), output_dim=settings["horizon"])
    state = state.replace(step=jnp.asarray(0, dtype=jnp.int32))
    ridge_weights = ridge_fit = None
    if settings.get("forecast_mode") == "residual":
        from experiments.electricity import horizon_ridge
        if settings["ridge"] != horizon_ridge.RECIPE:
            raise ValueError("Frozen ridge specification differs from implementation")
        ridge_weights, ridge_fit = horizon_ridge.fit(series)
    update, predict, _, _ = forecast.functions(state.graphdef, patch, objective, constant_feature=constant,
                                               ridge_weights=ridge_weights)
    schedule = make_learning_rate_schedule(config)
    count = parameter_count(state.params)
    identity = {**settings, "mechanism": runtime.mechanism(config.model), "seed": seed,
                "layers": config.model.num_layers, "width": config.model.hidden_size,
                "degree": config.model.attention_degree, "peak_rate": config.optim.learning_rate,
                "parameter_count": count, "budget": config.optim.total_steps}
    if "horizon_variant" in settings:
        identity["heads"] = config.model.num_heads
        if ridge_fit:
            identity["ridge_fit"] = ridge_fit
    print("Pilot", identity, flush=True)
    random_patch = patch if objective == "random" else None
    pilot_batch = next(sample.batches(seed, 1, 1, batch, random_patch=random_patch))
    acceptance = runtime.pilot(state, update, predict, pilot_batch, run / ".runtime")
    update_record(run, {"acceptance": acceptance, "parameter_count": count})
    write_json_atomic(run / "metadata.json", {**identity, "runtime": hardware})
    print("Pilot passed", acceptance, flush=True)

    history = run / "metrics.jsonl"
    rows = [json.loads(line) for line in history.read_text().splitlines()] if history.exists() else []
    if rows:
        state = runtime.restore(run / "checkpoints" / str(rows[-1]["step"]), state)
        if int(state.step) != len(rows) * interval or int(state.step) != rows[-1]["step"]:
            raise ValueError("Inconsistent resume point")
    mirror, wandb_id = tracking.init_run(config, hardware)
    update_record(run, {"wandb_run_id": wandb_id, "wandb_mirror_status": "active" if mirror else "unavailable"})
    try:
        for block in range(len(rows) + 1, blocks + 1):
            start = time.monotonic()
            logs = []
            for inputs in sample.batches(seed, block, interval, batch, random_patch=random_patch):
                state, stats = update(state, *inputs)
                logs.append(stats)
            stats = np.asarray(jax.device_get(logs))
            bad = np.flatnonzero(~np.isfinite(stats).all(axis=1))
            if len(bad):
                raise FloatingPointError("Nonfinite loss, gradients or parameters",
                                         (block-1) * interval + int(bad[0]) + 1)
            step = block * interval
            estimates = runtime.predictions(predict, state.params, validation.history, batch)
            try:
                scores = validation.scores(estimates)
            except FloatingPointError as error:
                raise FloatingPointError("Nonfinite validation", step) from error
            row = {"step": step, "train_mse": float(stats[:, 0].mean()),
                   "grad_norm_max": float(stats[:, 1].max()), "val_mse": scores["mse"],
                   "val_mae": scores["mae"], "val_mase24": scores["mase24"],
                   "learning_rate": float(schedule(step - 1)), "seconds": time.monotonic() - start}
            rows.append(row)
            runtime.commit_epoch(run, state, rows)
            print(json.dumps(row), flush=True)
            tracking._log(mirror, {"train/mse": row["train_mse"], "train/grad_norm_max": row["grad_norm_max"],
                                   "train/learning_rate": row["learning_rate"], "val/mse": scores["mse"],
                                   "val/mae": scores["mae"], "val/mase24": scores["mase24"]}, step)
        if int(state.step) != config.optim.total_steps:
            raise ValueError("Budget mismatch")
        best = runtime.best_row(rows)
        chosen = runtime.restore(run / "checkpoints" / str(best["step"]), state)
        if int(chosen.step) != best["step"]:
            raise ValueError("Selected checkpoint step mismatch")
        write_json_atomic(run / "best_validation.json",
                          {**best, "selection_rule": "minimum val_mse, earliest tie"})
        def prediction(x, context):
            return runtime.predictions(predict, chosen.params, x, batch)
        scores = data.evaluate(series, root, prediction, n_train=settings["customers"], customer_offset=offset)
        primary = scores["unseen_336"]
        if mirror:
            try:
                mirror.summary.update({"terminal/val_mse": rows[-1]["val_mse"],
                                       "terminal/best_step": best["step"],
                                       "test/unseen_mse": primary["mse"], "test/unseen_mae": primary["mae"]})
            except Exception as exc:
                print(f"Mirror summary unavailable ({type(exc).__name__})")
        return {**identity, **rows[-1], "best_step": best["step"], "best_val_mse": best["val_mse"],
                "test_mse": primary["mse"], "test_mae": primary["mae"], "scores": scores}
    finally:
        tracking.finish(mirror)
        if mirror:
            update_record(run, {"wandb_mirror_status": "finished"})


def complete(run, summary, attempts):
    checkpoint = None
    if "best_step" in summary:
        checkpoint = run / "checkpoints" / str(summary["best_step"])
        runtime.prune(checkpoint.parent, {checkpoint.name})
    artifacts = capture_artifacts(run, checkpoint)
    if checkpoint:
        artifacts["selected_checkpoint"].update(step=summary["best_step"], role="validation_best")
    attempts[-1].update(finished_utc=now(), exit_code=0)
    terminal = {key: summary[key] for key in ("step", "train_mse", "val_mse", "val_mae") if key in summary}
    update_record(run, {"status": "complete", "attempts": attempts, "terminal": terminal, **artifacts})
    print(f"COMPLETE {run.name} test_mse={summary.get('test_mse')} best_step={summary.get('best_step')}")


def execute(run, commit, root):
    record = load_run(run)
    if record["status"] in {"complete", "numerical_failure"}:
        return
    if run.parent != STUDY / "runs" or changes(ROOT, commit, STUDY.name, "transformer"):
        raise ValueError("Run or frozen execution set differs from launch commit")
    if digest(run / "config.yaml") != record["config"]["sha256"]:
        raise ValueError("Recipe checksum differs")
    dataset = data.manifest()
    study = load_study(STUDY)
    lock = digest(ROOT / "scaffolds/transformer/uv.lock")
    if dataset != study["dataset"] or lock != study["dependency_lock_sha256"]:
        raise ValueError("Dataset identity or dependency lock changed")
    sources = {}
    for key, source in dataset["data_files"].items():
        path = root / key / source["file"]
        if digest(path) != source["sha256"]:
            raise ValueError(f"Dataset checksum mismatch for {path}")
        sources[key] = dict(path=str(path), sha256=source["sha256"])
    recipe = yaml.safe_load((run / "config.yaml").read_text())
    baseline = "baselines" in recipe
    devices = jax.local_devices()
    if not baseline and (len(devices) != 1 or devices[0].platform != "gpu"):
        raise RuntimeError(f"Expected one GPU, received {devices}")
    hardware = dict(cluster="kennel", node=socket.gethostname(), gpu_count=0 if baseline else 1,
                    gpu_type=None if baseline else devices[0].device_kind,
                    cuda_environment=os.getenv("TRANSFORMER_CUDA_ENVIRONMENT"),
                    slurm_partition=os.environ["SLURM_JOB_PARTITION"], slurm_job_id=os.environ["SLURM_JOB_ID"],
                    slurm_array_id=os.environ["SLURM_ARRAY_JOB_ID"],
                    slurm_array_index=int(os.environ["SLURM_ARRAY_TASK_ID"]),
                    slurm_restart_count=int(os.getenv("SLURM_RESTART_COUNT", "0")), dependency_lock_sha256=lock,
                    jax=jax.__version__, backend=jax.default_backend(),
                    openblas_coretype=os.getenv("OPENBLAS_CORETYPE"),
                    attention_backend=recipe.get("model", {}).get("attention_backend"),
                    matmul_precision=os.getenv("JAX_DEFAULT_MATMUL_PRECISION"))
    attempts = [*record.get("attempts", []), {**hardware, "launch_commit": commit, "started_utc": now()}]
    update_record(run, {"status": "running", "home_cluster": "kennel", "source_commit": commit,
                        "runtime": hardware, "attempts": attempts, "dataset": sources,
                        "frozen_execution_sha256": frozen_hash(ROOT, commit, STUDY.name, "transformer")})
    try:
        output = run / "completion.json"
        if output.exists():
            complete(run, json.loads(output.read_text()), attempts)
            return
        series = data.read(root)
        if baseline:
            summary = baselines.evaluate(series, root)
        else:
            config = load_config(run / "config.yaml")
            if (ROOT / config.train.workdir).resolve() != run:
                raise ValueError("Run path does not match recipe")
            summary = train(run, root, series, config, hardware)
        summary["status"] = "complete"
        write_json_atomic(output, summary)
        complete(run, summary, attempts)
    except FloatingPointError as exc:
        history = run / "metrics.jsonl"
        last = json.loads(history.read_text().splitlines()[-1]) if history.exists() else None
        step = exc.args[1] if len(exc.args) > 1 else (last["step"] if last else 0)
        failure = {"step": step, "reason": str(exc.args[0]), "last_valid_row": last}
        print(f"NUMERICAL FAILURE {failure}")
        write_json_atomic(run / f"numerical_failure_step_{step}.json", failure)
        attempts[-1].update(finished_utc=now(), exit_code=0)
        update_record(run, {"status": "numerical_failure", "attempts": attempts,
                            "numerical_failure": failure, **capture_artifacts(run)})
    except Exception as exc:
        attempts[-1].update(finished_utc=now(), exit_code=1, error_type=type(exc).__name__)
        update_record(run, {"status": "failed", "attempts": attempts})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("commit")
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    (run / ".runtime").mkdir(exist_ok=True)
    with (run / ".runtime/run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(run, args.commit, args.root.resolve())
