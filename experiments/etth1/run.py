"""Execute one allocated ETTh1 recipe and record the held-out forecast."""
from __future__ import annotations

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

from experiments.etth1 import data, forecast
from experiments.etth1.prepare import read_recipe
from scaffolds.launch.frozen import changes, frozen_hash
from scaffolds.records import capture_artifacts, load_run, update_record
from scaffolds.transformer.models.architectures.continuous import create_continuous_state, parameter_count
from scaffolds.transformer.training import tracking
from scaffolds.transformer.training.metrics import write_json_atomic
from scaffolds.transformer.training.optim import make_learning_rate_schedule

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "experiments/etth1"


def now():
    return datetime.now(timezone.utc).isoformat()


def run_baselines(series, settings):
    context, horizon = settings["context"], settings["horizon"]
    x, y = data.windows(series, "test", context, horizon)
    predictions, alpha = data.baselines(series, context, horizon)
    results = {key: forecast.test_scores(x, y, pred) for key, pred in predictions.items()}
    results["linear"]["alpha"] = alpha
    return {"context": context, "horizon": horizon, "baselines": results}


def train(run, series, config, settings, runtime):
    context, horizon = settings["context"], settings["horizon"]
    patch_len = settings["patch_len"]
    batch_size = config.data.batch_size
    seed = config.train.seed
    scheme = forecast.mechanism(config.model)
    x, y = data.windows(series, "train", context, horizon)
    val_x, val_y = data.windows(series, "val", context, horizon)
    state = create_continuous_state(config, input_dim=patch_len, output_dim=horizon)
    state = state.replace(step=jnp.asarray(0, dtype=jnp.int32))
    update, predict = forecast.functions(state.graphdef, patch_len, settings["centering"])
    schedule = make_learning_rate_schedule(config)
    pilot_batch = next(forecast.batches(x, y, batch_size, seed, 1))
    print(f"Pilot {scheme} {settings} seed={seed}", flush=True)
    acceptance = forecast.pilot(state, update, predict, pilot_batch, run / ".runtime")
    count = parameter_count(state.params)
    update_record(run, {"acceptance": acceptance, "parameter_count": count})
    identity = {**settings, "mechanism": scheme, "seed": seed,
                "learning_rate": config.optim.learning_rate, "parameter_count": count}
    write_json_atomic(run / "metadata.json", {**identity, "runtime": runtime})
    print(f"Pilot passed {acceptance}, parameters={count}", flush=True)
    history = run / "metrics.jsonl"
    rows = [json.loads(line) for line in history.read_text().splitlines()] if history.exists() else []
    if rows:
        state = forecast.restore(run / "checkpoints" / str(rows[-1]["step"]), state)
        if int(state.step) != rows[-1]["step"]:
            raise ValueError("Metrics and optimizer step differ")
        print(f"Resuming after epoch {len(rows)}", flush=True)
    mirror, wandb_id = tracking.init_run(config, runtime)
    update_record(run, {"wandb_run_id": wandb_id, "wandb_mirror_status": "active" if mirror else "unavailable"})
    try:
        step = int(state.step)
        for epoch in range(len(rows) + 1, settings["epochs"] + 1):
            start = time.monotonic()
            logs = []
            sizes = []
            for batch in forecast.batches(x, y, batch_size, seed, epoch):
                state, stats = update(state, *batch)
                logs.append(stats)
                sizes.append(batch[2].sum())
            stats = np.asarray(jax.device_get(logs))
            bad = np.flatnonzero(~np.isfinite(stats).all(axis=1))
            if len(bad):
                failed_at = step + int(bad[0]) + 1
                raise FloatingPointError(f"Non-finite loss, gradient or parameters at update {failed_at}", failed_at)
            step += len(logs)
            estimates = forecast.predictions(predict, state.params, val_x, batch_size)
            try:
                val_mse, val_mae = forecast.scores(val_y, estimates)
            except FloatingPointError as error:
                raise FloatingPointError("Non-finite validation forecast", step) from error
            row = {
                "epoch": epoch, "step": step,
                "train_mse": float(np.average(stats[:, 0], weights=sizes)),
                "val_mse": val_mse, "val_mae": val_mae,
                "grad_norm_max": float(stats[:, 1].max()),
                "learning_rate": float(schedule(step - 1)),
                "seconds": time.monotonic() - start,
            }
            rows.append(row)
            forecast.commit_epoch(run, state, rows)
            print(json.dumps(row), flush=True)
            tracking._log(mirror, {"train/mse": row["train_mse"], "train/grad_norm_max": row["grad_norm_max"],
                                   "train/learning_rate": row["learning_rate"], "val/mse": val_mse,
                                   "val/mae": val_mae, "train/epoch": epoch}, step)

        if step != config.optim.total_steps or int(state.step) != step:
            raise ValueError("Optimizer and configured budgets disagree")
        best = forecast.best_row(rows)
        chosen = forecast.restore(run / "checkpoints" / str(best["step"]), state)
        write_json_atomic(run / "best_validation.json", {**best, "selection_rule": "minimum val_mse, earliest tie"})
        test_x, test_y = data.windows(series, "test", context, horizon)
        estimates = forecast.predictions(predict, chosen.params, test_x, batch_size)
        try:
            report = forecast.test_scores(test_x, test_y, estimates)
        except FloatingPointError as error:
            raise FloatingPointError("Non-finite test forecast", best["step"]) from error
        if mirror:
            try:
                mirror.summary.update({"terminal/val_mse": rows[-1]["val_mse"],
                                       "terminal/best_epoch": best["epoch"],
                                       "terminal/test_mse": report["test_mse"],
                                       "terminal/test_mae": report["test_mae"]})
            except Exception as exc:
                print(f"W&B summary unavailable ({type(exc).__name__})", flush=True)
        return {**identity, **rows[-1], "learning_rate": config.optim.learning_rate,
                "best_step": best["step"], "best_epoch": best["epoch"], **report}
    finally:
        tracking.finish(mirror)
        if mirror:
            update_record(run, {"wandb_mirror_status": "finished"})


def complete(run, summary, attempts):
    checkpoint = None
    if "best_step" in summary:
        checkpoint = run / "checkpoints" / str(summary["best_step"])
        forecast.prune(checkpoint.parent, {checkpoint.name})
    artifacts = capture_artifacts(run, checkpoint)
    if checkpoint:
        artifacts["selected_checkpoint"].update(step=summary["best_step"], role="validation_best")
    attempts[-1].update(finished_utc=now(), exit_code=0)
    terminal = {key: summary[key] for key in ("step", "epoch", "train_mse", "val_mse", "val_mae") if key in summary}
    update_record(run, {"status": "complete", "attempts": attempts, "terminal": terminal, **artifacts})
    print(f"COMPLETE {run.name} test_mse={summary.get('test_mse')} best_epoch={summary.get('best_epoch')}")


def execute(run, commit, dataset):
    record = load_run(run)
    if record["status"] in {"complete", "numerical_failure"}:
        return
    if run.parent != STUDY / "runs" or changes(ROOT, commit, "etth1", "transformer"):
        raise ValueError("Run path or frozen execution set differs from launch commit")
    config_path = run / "config.yaml"
    if hashlib.sha256(config_path.read_bytes()).hexdigest() != record["config"]["sha256"]:
        raise ValueError("Recipe checksum differs")
    recipe = yaml.safe_load(config_path.read_text())
    baseline = "baselines" in recipe
    devices = jax.local_devices()
    if not baseline and (len(devices) != 1 or devices[0].platform != "gpu"):
        raise RuntimeError(f"Expected one GPU, received {devices}")
    runtime = {
        "cluster": "kennel", "node": socket.gethostname(), "gpu_count": 0 if baseline else 1,
        "gpu_type": None if baseline else devices[0].device_kind,
        "cuda_environment": os.getenv("TRANSFORMER_CUDA_ENVIRONMENT"),
        "slurm_partition": os.environ["SLURM_JOB_PARTITION"], "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "slurm_array_id": os.environ["SLURM_ARRAY_JOB_ID"],
        "slurm_array_index": int(os.environ["SLURM_ARRAY_TASK_ID"]),
        "slurm_restart_count": int(os.getenv("SLURM_RESTART_COUNT", "0")),
        "dependency_lock_sha256": hashlib.sha256((ROOT / "scaffolds/transformer/uv.lock").read_bytes()).hexdigest(),
        "jax": jax.__version__, "backend": jax.default_backend(),
        "attention_backend": recipe.get("model", {}).get("attention_backend"),
        "matmul_precision": os.getenv("JAX_DEFAULT_MATMUL_PRECISION"),
    }
    # Holdout recipes point to the trained models and have no model section of their own.
    is_b1 = recipe.get("model", {}).get("attention_b1") == "full"
    panel = recipe.get("parents", [])
    if is_b1 or any(parent["mechanism"] == "b1" for parent in panel):
        from scaffolds.transformer.training.forecast import forecast_runtime
        if os.getenv("FORECAST_B1") != "1":
            raise RuntimeError("B1 requires FORECAST_B1=1 in the ETTh1 launcher")
        source = STUDY / "runs" / panel[0]["run_id"] / "config.yaml" if panel else config_path
        model_config, _ = read_recipe(source)
        runtime.update(forecast_runtime(model_config))
        if runtime["attention_backend"] != "fused":
            raise ValueError("ETTh1 B1 requires the fused backend")
    attempt = {**runtime, "launch_commit": commit, "started_utc": now()}
    attempts = [*record.get("attempts", []), attempt]
    update_record(run, {
        "status": "running", "home_cluster": "kennel", "source_commit": commit, "runtime": runtime,
        "attempts": attempts, "frozen_execution_sha256": frozen_hash(ROOT, commit, "etth1", "transformer"),
        "dataset": {"path": str(dataset), "sha256": data.SOURCE["sha256"]},
    })
    try:
        output = run / "completion.json"
        if output.exists():
            complete(run, json.loads(output.read_text()), attempts)
            return
        series = data.load_series(dataset)
        if recipe.get("experiment_kind") == "temporal_holdout":
            from experiments.etth1.holdout import evaluate
            other = Path(os.environ.get("ETTH2_CSV", dataset.parent.parent / "etth2" / "ETTh2.csv")).resolve()
            update_record(run, {"transfer": {"path": str(other)}})
            summary = evaluate(recipe, series, dataset, other)
            update_record(run, {"acceptance": {
                "status": "passed", "checkpoints_replayed": len(summary["forecasts"]),
                "max_abs_test_mse_difference": summary["max_abs_test_mse_difference"],
            }})
        elif baseline:
            summary = run_baselines(series, recipe["data"]["dataset_config"])
        else:
            config, settings = read_recipe(config_path)
            if (ROOT / config.train.workdir).resolve() != run:
                raise ValueError("Run path does not match recipe")
            summary = train(run, series, config, settings, runtime)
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
        attempt.update(finished_utc=now(), exit_code=1, error_type=type(exc).__name__)
        update_record(run, {"status": "failed", "attempts": attempts})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("commit")
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    (run / ".runtime").mkdir(exist_ok=True)
    with (run / ".runtime/run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(run, args.commit, args.dataset.resolve())
