"""Train on LOTSA and synthetic windows, then evaluate one terminal checkpoint."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import functools
import json
import os
from pathlib import Path
import socket
import time
import uuid

import jax
import numpy as np
import yaml

from experiments.time_series_bea import gift
from experiments.time_series_bea.prepare import STUDY, ROOT, decoder, identities, recipe
from scaffolds.launch.frozen import changes, frozen_hash
from scaffolds.records import capture_artifacts, load_run, update_record
from scaffolds.transformer.attention.bea import check_fused
from scaffolds.transformer.data.lotsa import BatchSampler, digest
from scaffolds.transformer.models.architectures.continuous import parameter_count
from scaffolds.transformer.training import forecast, patch_forecast, tracking
from scaffolds.transformer.training.metrics import _write_text_atomic, write_json_atomic


def _mirror(run, config, runtime):
    try:
        import wandb
        identity = run / "wandb_run.json"
        run_id = json.loads(identity.read_text())["run_id"] if identity.exists() else uuid.uuid4().hex
        write_json_atomic(identity, {"run_id": run_id})
        mechanism = config["model"]["attention_kernel"]
        mirror = wandb.init(entity="rafah-massachusetts-institute-of-technology",
                            project="functional-memory", group=STUDY.name, name=f"{mechanism}-{run.name}",
                            id=run_id, resume="allow", dir=str(run), config={**config, "runtime": runtime},
                            tags=[mechanism, runtime["gpu_type"], "kennel"], settings=wandb.Settings(init_timeout=30))
        mirror.define_metric("step")
        for prefix in tracking.METRIC_PREFIXES:
            mirror.define_metric(prefix, step_metric="step")
    except Exception as exc:
        print("W&B unavailable", type(exc).__name__)
        update_record(run, {"wandb_mirror_status": "unavailable"})
        return None
    update_record(run, {"wandb_mirror_status": "active", "wandb_run_id": run_id})
    return mirror


def batches(sample, start, stop):
    """Bounded host prefetch. Ordinal, not thread ordering, determines the batch."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        upcoming = deque()
        for step in range(start, stop):
            upcoming.append(pool.submit(sample, step))
            if len(upcoming) == 4:
                yield upcoming.popleft().result()
        while upcoming:
            yield upcoming.popleft().result()


def resume(run, initial):
    path = run / "metrics.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []
    if not rows:
        if any((run / "checkpoints").iterdir()):
            raise RuntimeError("Restart files exist without a committed training cursor")
        return initial, []
    step = rows[-1]["step"]
    checkpoint = run / "checkpoints" / str(step)
    if digest(checkpoint / "state.msgpack") != rows[-1]["checkpoint_sha256"]:
        raise ValueError("Restart checksum differs")
    state = forecast.restore(checkpoint, initial)
    if int(state.step) != step:
        raise ValueError("Inconsistent optimizer and sampler cursor")
    return state, rows


def commit(run, state, rows):
    path = run / "checkpoints" / str(int(state.step))
    forecast.save(path, state)
    rows[-1]["checkpoint_sha256"] = digest(path / "state.msgpack")
    _write_text_atomic(run / "metrics.jsonl", "".join(
        json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows))
    forecast.prune(path.parent, {path.name})


def fit(run, state, update, sample, rate, rows, config, mirror):
    stop = config["optim"]["total_steps"]
    interval = config["train"]["log_every"]
    start = int(state.step)
    elapsed = time.monotonic()
    stats = []
    for step, batch in enumerate(batches(sample, start, stop), start + 1):
        state, check = update(state, *batch)
        stats.append(check)
        if step % interval and step != stop:
            continue
        scores = np.asarray(jax.device_get(stats))
        bad = np.flatnonzero(~np.isfinite(scores).all(axis=1))
        if len(bad):
            where = int(bad[0])
            names = ("loss", "gradient_norm", "parameter_norm")
            invalid = [k for k, x in zip(names, scores[where]) if not np.isfinite(x)]
            raise FloatingPointError(f"Nonfinite {invalid}", step - len(stats) + where + 1)
        row = dict(step=step, loss=float(scores[:, 0].mean()), grad_norm_max=float(scores[:, 1].max()),
                   parameter_norm=float(scores[-1, 2]), learning_rate=float(rate(step-1)),
                   seconds=time.monotonic() - elapsed)
        rows.append(row)
        print(json.dumps(row))
        tracking._log(mirror, {f"train/{k}": v for k, v in row.items() if k != "step"}, step)
        if step == interval or step % config["train"]["save_every"] == 0 or step == stop:
            commit(run, state, rows)
        stats.clear()
        elapsed = time.monotonic()
    if int(state.step) != stop or not rows or rows[-1]["step"] != stop:
        raise ValueError("Training budget mismatch")
    return state


def evaluate(run, root, config, state, predict, rows):
    # Each result is tied to a particular terminal weight file, even across preemptions.
    path = run / ".runtime" / "evaluation.json"
    key = rows[-1]["checkpoint_sha256"]
    cache = json.loads(path.read_text()) if path.exists() else {"checkpoint": key, "configs": {}}
    if cache["checkpoint"] != key:
        raise ValueError("Evaluation cache belongs to a different checkpoint")

    def report(name, row):
        cache["configs"][name] = row
        write_json_atomic(path, cache)
        print("GIFT-Eval", len(cache["configs"]), name, row["point_mase_ratio"])

    task = config["data"]["dataset_config"]
    scores = gift.evaluate(root / "gift_eval", functools.partial(predict, state.params),
                           task["context"], config["data"]["batch_size"], completed=cache["configs"],
                           bucket_patch=task["patch"], on_config=report)
    if set(scores["configs"]) != set(gift.tasks(root / "gift_eval")) or scores["aggregate"]["count"] != 97:
        raise ValueError("Incomplete GIFT-Eval panel")
    return scores


def train(run, root, config, runtime):
    train = config["train"]
    cfg = decoder(config)
    data = BatchSampler(root / "lotsa", train["seed"])
    sample = functools.partial(data.batch, batch_size=config["data"]["batch_size"],
                               context=config["data"]["dataset_config"]["context"], horizon=cfg.horizon)
    print("Qualifying", cfg.mechanism, runtime)
    parity = check_fused(cfg.mechanism, precision=cfg.dot_precision)
    state, rate = patch_forecast.initialize(cfg, train["seed"], config["optim"])
    update, predict, _ = patch_forecast.functions(state.graphdef, cfg)
    count = parameter_count(state.params)
    # Exercise the high-variance Bitcoin window during the disposable pilot.
    # The real sampler cursor comes exclusively from the checkpoint.
    values, observed = sample(785)
    pilot = forecast.pilot(state, update, lambda p, x: predict(p, x[:, :-cfg.horizon], observed[:, :-cfg.horizon]),
                           (values, observed), run / ".runtime")
    print("Pilot passed", count, pilot)
    update_record(run, {"acceptance": {**pilot, "kernel": parity}, "parameter_count": count, "status": "running"})
    state, rows = resume(run, state)
    if rows:
        print("Restored verified checkpoint at step", int(state.step))
    write_json_atomic(run / "metadata.json", dict(parameter_count=count, runtime=runtime,
                                                  mechanism=cfg.mechanism, seed=train["seed"]))
    mirror = _mirror(run, config, runtime)
    try:
        state = fit(run, state, update, sample, rate, rows, config, mirror)
        step = int(state.step)
        scores = evaluate(run, root, config, state, predict, rows)
        summary = dict(status="complete", step=step, selection="terminal",
                       loss=rows[-1]["loss"], scores=scores, **scores["aggregate"])
        if mirror:
            try:
                mirror.summary.update({"terminal/loss": summary["loss"],
                                       **{f"test/{k}": v for k, v in scores["aggregate"].items()}})
            except Exception as exc:
                print("W&B summary unavailable", type(exc).__name__)
        return summary
    finally:
        tracking.finish(mirror)
        if mirror:
            update_record(run, {"wandb_mirror_status": "finished"})


def execute(run, commit_id, root):
    record = load_run(run)
    if record["status"] in ("complete", "numerical_failure"):
        return
    if run.parent != STUDY / "runs" or changes(ROOT, commit_id, STUDY.name, "transformer"):
        raise ValueError("Wrong study or execution set changed")
    frozen = frozen_hash(ROOT, commit_id, STUDY.name, "transformer")
    if record.get("frozen_execution_sha256", frozen) != frozen:
        raise ValueError("Requeue must preserve the frozen execution set")
    if digest(run / "config.yaml") != record["config"]["sha256"]:
        raise ValueError("Run recipe changed")
    config = yaml.safe_load((run / "config.yaml").read_text())
    expected = recipe(config["model"]["attention_kernel"], config["data"]["dataset_config"]["patch"],
                      tokens=config["data"]["sequence_length"],
                      dot_precision=config["model"].get("attention_dot_precision", "split"),
                      gradient_checkpointing=config["train"]["gradient_checkpointing"])
    expected["train"].update(workdir=str(run.relative_to(ROOT)),
                             checkpoint_dir=str((run / "checkpoints").relative_to(ROOT)))
    if config != expected:
        raise ValueError("Unexpected reproduction recipe")
    study = yaml.safe_load((STUDY / "sweep.yaml").read_text())
    manifests = identities(root)
    lock = digest(ROOT / "scaffolds/transformer/uv.lock")
    if (study["run_ids"].count(run.name) != 1 or manifests != study["manifests"]
            or lock != study["dependency_lock_sha256"]):
        raise ValueError("Study membership, data or dependency lock changed")
    devices = jax.local_devices()
    if len(devices) != 1 or devices[0].platform != "gpu":
        raise RuntimeError(f"Expected one GPU, received {devices}")
    runtime = dict(cluster="kennel", gpu_type=devices[0].device_kind, gpu_count=1, node=socket.gethostname(),
                   attention_backend="triton_bea", jax=jax.__version__, cuda=os.environ["TRANSFORMER_CUDA_ENVIRONMENT"],
                   attention_dot_precision=config["model"].get("attention_dot_precision", "split"),
                   gradient_checkpointing=config["train"]["gradient_checkpointing"],
                   dependency_lock_sha256=lock, slurm_partition=os.environ["SLURM_JOB_PARTITION"],
                   slurm_job_id=os.environ["SLURM_JOB_ID"], slurm_restart_count=int(os.getenv("SLURM_RESTART_COUNT", 0)))
    attempt = dict(**runtime, launch_commit=commit_id, started_utc=datetime.now(timezone.utc).isoformat())
    update_record(run, dict(status="acceptance", source_commit=commit_id, runtime=runtime,
                            attempts=[*record.get("attempts", []), attempt], frozen_execution_sha256=frozen,
                            dataset={"root": str(root), "manifests": manifests}))
    try:
        output = run / "completion.json"
        if not output.exists():
            write_json_atomic(output, train(run, root, config, runtime))
        summary = json.loads(output.read_text())
        step = summary["step"]
        folder = run / "checkpoints" / str(step)
        forecast.prune(folder.parent, {folder.name})
        artifacts = capture_artifacts(run, folder)
        artifacts["selected_checkpoint"].update(step=step, role="terminal")
        update_record(run, dict(status="complete", terminal={"step": step, **summary["scores"]["aggregate"]},
                                checkpoint_retention="terminal_pending_verification", **artifacts))
        print("Complete", run.name, summary["scores"]["aggregate"])
    except FloatingPointError as exc:
        history = run / "metrics.jsonl"
        last = json.loads(history.read_text().splitlines()[-1]) if history.exists() else None
        failure = dict(step=int(exc.args[1]) if len(exc.args) > 1 else (last["step"] if last else 0),
                       reason=str(exc.args[0]), last_valid_row=last)
        write_json_atomic(run / f"numerical_failure_step_{failure['step']}.json", failure)
        update_record(run, {"status": "numerical_failure", "numerical_failure": failure, **capture_artifacts(run)})
        print("Numerical failure", failure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("commit")
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    execute(args.run.resolve(), args.commit, args.root.resolve())
