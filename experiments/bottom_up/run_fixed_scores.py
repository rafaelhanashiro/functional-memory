"""Execute one registered fixed-score categorical experiment in its GPU allocation."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import socket

import jax
import wandb
import yaml

from experiments.bottom_up.fixed_scores import RULE_WEIGHTS, fit
from scaffolds.launch.frozen import changes, frozen_hash
from scaffolds.records import capture_artifacts, load_run, update_record
from scaffolds.transformer.training.metrics import _write_text_atomic, write_json_atomic


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "experiments/bottom_up"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def check_recipe(config, run):
    fixed, train, optim = config["fixed_scores"], config["train"], config["optim"]
    if fixed["scores"] != [0, 1, 2] or tuple(fixed["weights"]) != RULE_WEIGHTS[fixed["rule"]]:
        raise ValueError("Recipe does not match the generator's scores and weights")
    initial = {"exp": "unit_score_scale", "poly4": "taylor_square_factors"}
    if fixed["initialization"] != initial[fixed["model"]] or fixed["seed"] != train["seed"]:
        raise ValueError("Recipe does not match the head initialization or label seed")
    expected = dict(algorithm="adam", beta1=.9, beta2=.999, epsilon=1e-8, schedule="cosine", weight_decay=0)
    if any(optim[key] != value for key, value in expected.items()):
        raise ValueError("Recipe does not match the implemented optimizer")
    if config["data"]["generator"] != "numpy_pcg64_fixed_scores_v1":
        raise ValueError("Unknown label generator")
    if (ROOT / train["workdir"]).resolve() != run or (ROOT / train["checkpoint_dir"]).resolve() != run / "checkpoints":
        raise ValueError("Recipe must write to the allocated run directory")


def mirror(run, config, runtime, rows, best):
    train, model = config["train"], config["fixed_scores"]["model"]
    identity = dict(entity=train["wandb_entity"], project=train["wandb_project"],
                    run_name=load_run(run)["label"], run_id=run.name)
    write_json_atomic(run / "wandb_run.json", identity)
    with wandb.init(entity=identity["entity"], project=identity["project"], id=run.name, resume="allow",
                    name=identity["run_name"], group=train["wandb_group"], mode=train["wandb_mode"], dir=str(run),
                    tags=["fixed_scores", model, config["fixed_scores"]["rule"], runtime["gpu_type"]],
                    config=config, settings=wandb.Settings(init_timeout=45)) as tracker:
        tracker.define_metric("train/examples")
        for family in ("val/*", "attention/*"):
            tracker.define_metric(family, step_metric="train/examples")
        next_history_step = tracker.step
        for row in rows:
            if row["step"] < next_history_step:
                continue
            payload = {"train/examples": row["examples"], "val/population_kl": row["population_kl"],
                       "val/nll": row["validation_nll"]}
            for score, weight in enumerate(row["relative_weights"]):
                payload[f"attention/{model}/head0/relative_weight_score_{score}"] = weight
            tracker.log(payload, step=row["step"])
        last = rows[-1]
        tracker.summary.update({"terminal/population_kl": last["population_kl"],
                                "terminal/validation_nll": last["validation_nll"],
                                "terminal/examples": last["examples"], "best/population_kl": best["population_kl"],
                                "best/step": best["step"]})


def execute(run, launch_commit):
    if run.parent != STUDY / "runs":
        raise ValueError("Run must be allocated under experiments/bottom_up/runs")
    changed = changes(ROOT, launch_commit, "bottom_up", "transformer")
    if changed:
        raise RuntimeError(f"Frozen execution set differs from launch commit: {changed}")
    record = load_run(run)
    config_path = run / "config.yaml"
    if hashlib.sha256(config_path.read_bytes()).hexdigest() != record["config"]["sha256"]:
        raise ValueError("Allocated recipe checksum differs")
    config = yaml.safe_load(config_path.read_bytes())
    check_recipe(config, run)
    job_id = os.environ["SLURM_JOB_ID"]
    if os.environ.get("FIXED_SCORES_TESTED") != "1":
        raise RuntimeError("The allocation must pass the fixed-score tests before training")
    devices = jax.local_devices()
    if len(devices) != 1 or devices[0].platform != "gpu":
        raise RuntimeError(f"Run requires a single GPU, received {devices}")
    device = devices[0]
    runtime = dict(backend=jax.default_backend(), gpu_type=device.device_kind, gpu_count=len(devices),
                   node=socket.gethostname(), slurm_partition=os.environ["SLURM_JOB_PARTITION"],
                   slurm_job_id=job_id, slurm_restart_count=os.environ.get("SLURM_RESTART_COUNT", "0"),
                   versions={dist: version(dist) for dist in ("jax", "jaxlib", "numpy", "optax", "wandb")},
                   dependency_lock_sha256=hashlib.sha256((ROOT / "scaffolds/transformer/uv.lock").read_bytes()).hexdigest())
    attempt = dict(launch_commit=launch_commit, started_utc=utc_now(), **runtime)
    attempts = [*record.get("attempts", []), attempt]
    if record["status"] == "complete":
        attempt.update(exit_code=0, finished_utc=utc_now(), already_complete=True)
        update_record(run, {"attempts": attempts})
        return
    fixed, optim, train = config["fixed_scores"], config["optim"], config["train"]
    rule, model, seed = fixed["rule"], fixed["model"], fixed["seed"]
    frozen = frozen_hash(ROOT, launch_commit, "bottom_up", "transformer")
    update_record(run, dict(status="running", home_cluster="kennel", attempts=attempts, seed=seed,
                            source_commit=launch_commit, frozen_execution_sha256=frozen,
                            acceptance={"status": "passed", "checks": ["fixed-score tests in GPU allocation"]},
                            runtime=runtime, log_path=str(run / "training.log"), wandb_run_id=run.name))
    try:
        rows, identity = fit(rule, model, seed, batch_size=config["data"]["batch_size"], steps=optim["total_steps"],
                             eval_every=train["eval_every"], learning_rate=optim["learning_rate"],
                             min_learning_rate=optim["min_learning_rate"])
        if identity["training_stream_sha256"] != config["data"]["training_stream_sha256"]:
            raise ValueError("Sampled training stream differs from its frozen recipe")
        truth = [w / sum(fixed["weights"]) for w in fixed["weights"]]
        entropy = -sum(p * math.log(p) for p in truth)
        for row in rows:
            row["validation_nll"] = entropy + row["population_kl"]
        last = rows[-1]
        best = min(rows, key=lambda row: (row["population_kl"], -row["step"]))
        checkpoint = run / "checkpoints" / str(best["step"])
        write_json_atomic(checkpoint / "parameters.json", {"model": model, "step": best["step"], "parameters": best["parameters"]})
        write_json_atomic(run / "best_validation.json", {"selection_rule": "lowest_population_kl_latest_on_tie", **best})
        write_json_atomic(run / "data_identity.json", identity)
        write_json_atomic(run / "metadata.json", {"model_id": model, "condition": rule, "parameter_count": len(best["parameters"]),
                                                  "seed": seed, "source_commit": launch_commit, "runtime": runtime})
        _write_text_atomic(run / "metrics.jsonl", "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows))
        try:
            mirror(run, config, runtime, rows, best)
            mirror_status = "synced"
        except wandb.errors.Error as error:
            mirror_status = type(error).__name__
            print(f"W&B mirror error: {mirror_status}; metrics saved locally", flush=True)
        completion = {"status": "complete", **last, "validation_perplexity": math.exp(last["validation_nll"])}
        write_json_atomic(run / "completion.json", completion)
        descriptors = capture_artifacts(run, checkpoint)
        descriptors["selected_checkpoint"].update(step=best["step"], role="validation_best")
        attempt.update(exit_code=0, finished_utc=utc_now())
        update_record(run, dict(status="complete", attempts=attempts, terminal=completion,
                                wandb_mirror_status=mirror_status, **descriptors))
        print(f"{run.name} {rule} {model} seed={seed} terminal_KL={last['population_kl']:.8g} best_step={best['step']}", flush=True)
    except Exception as error:
        attempt.update(exit_code=1, finished_utc=utc_now(), error_type=type(error).__name__)
        update_record(run, {"attempts": attempts, "status": "failed"})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("launch_commit")
    args = parser.parse_args()
    execute(args.run.resolve(), args.launch_commit)


if __name__ == "__main__":
    main()
