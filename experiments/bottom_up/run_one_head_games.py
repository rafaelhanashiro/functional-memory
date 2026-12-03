"""Run one registered single-head Transformer++ game fit on Kennel."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

import jax
import yaml

from experiments.bottom_up.one_head_fit import SINGLE_RULE, fit
from scaffolds.launch.frozen import changes, frozen_hash
from scaffolds.records import capture_artifacts, load_run, update_record
from scaffolds.transformer.attention.backends.selection import resolve_attention_backend
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.data.packed import manifest_fingerprint
from scaffolds.transformer.training import tracking
from scaffolds.transformer.training.metrics import write_json_atomic


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "experiments/bottom_up"
TEST = "experiments/bottom_up/tests/test_one_head_fit.py"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def checked_recipe(run, commit, record, qualification=TEST):
    modified = changes(ROOT, commit, "bottom_up", "transformer")
    if modified:
        raise ValueError(f"Frozen paths differ from launch commit: {modified}")
    subprocess.run(["git", "diff", "--quiet", commit, "--", qualification], cwd=ROOT, check=True)
    path = run / "config.yaml"
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["config"]["sha256"]:
        raise ValueError("Run configuration differs from its allocation")
    config = load_config(path)
    if ((ROOT / config.train.workdir).resolve() != run
            or (ROOT / config.train.checkpoint_dir).resolve() != run / "checkpoints"):
        raise ValueError("Output or checkpoint directory differs from the run's own directory")
    for split, manifest in (("train", config.data.train_manifest), ("eval", config.data.eval_manifest)):
        if manifest_fingerprint(manifest) != record["dataset_manifest_sha256"][split]:
            raise ValueError(f"{split} manifest differs from its allocation")
        shard, = json.loads(Path(manifest).read_bytes())["shards"]
        with (Path(manifest).parent / shard["path"]).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != record["dataset_shard_sha256"][split]:
                raise ValueError(f"{split} shard differs from the construction record")
    config.train.source_commit = commit
    return config


def log_evaluation(tracker, row):
    step = row["step"]
    payload = {"train/examples": row["examples"], "train/learning_rate": row["learning_rate"],
               "val/nll": row["validation_nll"], "val/answer_kl": row["answer_kl"],
               "val/max_probability_error": row["max_probability_error"]}
    if row["train_nll"] is not None:
        payload["train/nll"] = row["train_nll"]
    for pos, value in enumerate(row.get("mean_answer_probs", [])):
        payload[f"val/mean_answer_probability_{pos}"] = value
    for rule, values in row.get("by_rule", {}).items():
        for name in ("answer_kl", "answer_nll", "validation_nll", "max_probability_error"):
            payload[f"val/{rule}/{name}"] = values[name]
    for split, values in row.get("by_split", {}).items():
        payload.update({f"val/{split}/{key}": value for key, value in values.items() if isinstance(value, (int, float))})
    tracking._log(tracker, payload, step)
    print(f"step={step} answer_kl={row['answer_kl']:.6g} "
          f"worst_probability_error={row['max_probability_error']:.6g}", flush=True)


def mirror_summary(tracker, best, terminal, probe, kernel, reason):
    if tracker is None:
        return
    payload = {"terminal/stop_reason": reason}
    for role, row in (("best", best), ("terminal", terminal)):
        for key in ("step", "examples", "answer_kl", "max_probability_error", "validation_nll"):
            payload[f"{role}/{key}"] = row[key]
        for rule, values in row.get("by_rule", {}).items():
            for name in ("answer_kl", "max_probability_error", "validation_nll"):
                payload[f"{role}/{rule}/{name}"] = values[name]
        for split, values in row.get("by_split", {}).items():
            payload.update({f"{role}/{split}/{key}": value for key, value in values.items() if isinstance(value, (int, float))})
        if probe is None:
            continue
        permutations = probe[role]["permutations"]
        for field in ("scores", "weights"):
            for pos, values in enumerate(zip(*(sample[field] for sample in permutations), strict=True)):
                payload[f"attention/{kernel}/{role}/{field}_position_{pos}"] = sum(values) / len(values)
    try:
        tracker.summary.update(payload)
    except Exception as error:
        print(f"wandb_summary_failed={type(error).__name__}; metrics_saved_locally=true", flush=True)


def prune_terminal(run, best_step, terminal_step):
    if best_step != terminal_step:
        path = run / "checkpoints" / str(int(terminal_step))
        if path.is_dir():
            shutil.rmtree(path)


def execute(run, commit, *, task="one_head_games", qualification=TEST, game=SINGLE_RULE, trainer=fit):
    if run.parent != STUDY / "runs":
        raise ValueError("Expected a registered bottom_up run")
    rec = load_run(run)
    config = checked_recipe(run, commit, rec, qualification)
    if rec["status"] == "complete":
        prune_terminal(run, rec["selected_checkpoint"]["step"], rec["terminal"]["step"])
        return
    if rec["status"] == "numerical_failure":
        raise RuntimeError("Run has a recorded numerical failure")

    convergence = yaml.safe_load((STUDY / "sweep.yaml").read_text())["tasks"][task]["convergence"]
    attempt = dict(slurm_job_id=os.environ["SLURM_JOB_ID"], restart_count=int(os.environ.get("SLURM_RESTART_COUNT", 0)),
                   started_utc=utc_now(), partition=os.environ["SLURM_JOB_PARTITION"], node=socket.gethostname(),
                   launch_commit=commit)
    attempts = [*rec.get("attempts", []), attempt]
    frozen = frozen_hash(ROOT, commit, "bottom_up", "transformer")
    update_record(run, dict(status="acceptance", attempts=attempts, home_cluster="kennel", source_commit=commit,
                            frozen_execution_sha256=frozen, log_path=str(run / "training.log")))
    tracker = None
    stage = "acceptance"
    try:
        # Run qualification in a child process so its XLA memory is released before the full fit.
        subprocess.run([sys.executable, "-m", "pytest", "-q", qualification], cwd=ROOT, check=True)
        devices = jax.local_devices()
        if len(devices) != 1 or devices[0].platform != "gpu":
            raise RuntimeError(f"Expected one GPU, received {devices}")
        runtime = tracking.runtime_settings(len(devices), devices[0].device_kind)
        runtime.update(backend=jax.default_backend(), attention_backend=resolve_attention_backend(
            config.model, dtype=config.train.dtype, sequence_length=config.model.max_seq_len),
            node=attempt["node"], partition=attempt["partition"],
            dtype=config.train.dtype, dependency_lock_sha256=hashlib.sha256(
                (ROOT / "scaffolds/transformer/uv.lock").read_bytes()).hexdigest(),
            jax_version=jax.__version__)
        attempt.update(gpu_type=runtime["device_kind"], gpu_count=len(devices))
        rule = config.data.dataset_config
        kernel = "exp" if config.model.attention_degree is None else "poly4"
        tracker, tracker_id = tracking.init_run(config, runtime)
        if tracker is not None:
            try:
                tracker.config.update({"convergence": convergence, "sampling_rule": rule})
            except Exception as error:
                print(f"wandb_config_failed={type(error).__name__}", flush=True)
        update_record(run, dict(status="running", attempts=attempts, runtime=runtime, seed=config.train.seed,
                                acceptance={"status": "passed", "gpu_pytest": qualification,
                                            "test_sha256": hashlib.sha256((ROOT / qualification).read_bytes()).hexdigest()},
                                wandb_run_id=tracker_id))
        stage = "fit"
        output = trainer(config, rule, run_dir=run, convergence=convergence,
                     on_eval=lambda row: log_evaluation(tracker, row), game=game)
        terminal, best = output["terminal"], output["best"]
        reason = output["stop_reason"]
        completion = dict(terminal, status="complete", stop_reason=reason,
                          validation_perplexity=math.exp(terminal["validation_nll"]))
        write_json_atomic(run / "metadata.json", dict(condition=rule, model_id=task,
                          parameter_count=output["parameter_count"], seed=config.train.seed, runtime=runtime,
                          source_commit=commit, **output.get("model_metadata", {})))
        probe_path = run / "head_probe.json"
        probe = json.loads(probe_path.read_bytes()) if probe_path.is_file() else None
        mirror_summary(tracker, best, terminal, probe, kernel, reason)
        write_json_atomic(run / "completion.json", completion)
        assets = capture_artifacts(run, run / "checkpoints" / str(best["step"]))
        assets["selected_checkpoint"].update(step=best["step"], role="validation_best")
        attempt.update(finished_utc=utc_now(), exit_code=0)
        update_record(run, dict(status="complete", attempts=attempts, terminal=completion,
                                wandb_mirror_status="online" if tracker is not None else "unavailable", **assets))
        print(f"finished={run.name} reason={reason} best_step={best['step']} final_step={terminal['step']}")
    except FloatingPointError as error:
        if not hasattr(error, "step"):
            raise
        failure = dict(step=error.step, error=str(error), timestamp_utc=utc_now(), source_commit=commit)
        write_json_atomic(run / f"numerical_failure_step_{error.step}.json", failure)
        attempt.update(exit_code=1, finished_utc=utc_now())
        update_record(run, dict(status="numerical_failure", attempts=attempts, **capture_artifacts(run)))
        raise
    except Exception as error:
        attempt.update(exit_code=1, finished_utc=utc_now(), stage=stage, error_type=type(error).__name__)
        update_record(run, dict(status="acceptance_failed" if stage == "acceptance" else "failed", attempts=attempts))
        raise
    finally:
        tracking.finish(tracker)
    prune_terminal(run, best["step"], terminal["step"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("launch_commit")
    args = parser.parse_args()
    execute(args.run.resolve(), args.launch_commit)
