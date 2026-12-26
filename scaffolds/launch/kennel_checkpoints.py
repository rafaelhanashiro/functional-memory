"""Place new Kennel runs' checkpoints and pilot state on shared scratch.

Keep the recipe paths unchanged. Only runs staged here can retire weights.
Launchers call finish after the worker and its final evaluation have succeeded.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil

import yaml

from scaffolds.records import _sha256, _tree_descriptor, load_run, update_record, validate_record


SCRATCH = Path("/data/cl/scratch/rafah")
LINKS = ("checkpoints", ".runtime")


def _private(path: Path, *, create: bool) -> None:
    if create:
        path.mkdir(mode=0o700, exist_ok=True)
    if (path.is_symlink() or not path.is_dir() or path.stat().st_uid != os.getuid()
            or path.stat().st_mode & 0o077):
        raise ValueError(f"Missing or unsafe private scratch directory: {path}")


def _check_mount(run: Path) -> None:
    if SCRATCH.resolve(strict=True) != SCRATCH or SCRATCH.stat().st_dev == run.stat().st_dev:
        raise ValueError("Kennel shared scratch must be mounted separately from the worktree")


def _root(run: Path, record: dict, *, create: bool) -> Path:
    if (run.parent.name != "runs" or run.parents[2].name != "experiments"
            or run.is_symlink() or record.get("home_cluster") not in (None, "kennel")):
        raise ValueError(f"Expected a Kennel experiment run: {run}")
    _check_mount(run)
    parent = SCRATCH / "functional-memory"
    _private(parent, create=create)
    study = parent / run.parents[1].name
    _private(study, create=create)
    root = study / run.name
    if create:
        root.mkdir(mode=0o700)  # Never adopt files left by another checkout.
    _private(root, create=False)
    return root


def _verify_links(run: Path, record: dict) -> Path:
    root = _root(run, record, create=False)
    storage = record["kennel_scratch"]
    if storage["root"] != str(root):
        raise ValueError("Scratch root differs from the original allocation")
    # A preemption can split initial staging. Only that state may create links.
    staging = storage["state"] == "staging"
    for name in LINKS:
        _private(root / name, create=staging)
        link = run / name
        if staging and not os.path.lexists(link):
            link.symlink_to(root / name, target_is_directory=True)
        if not link.is_symlink() or link.readlink() != root / name:
            raise ValueError(f"Missing or redirected scratch link: {link}")
    if staging:
        update_record(run, {"kennel_scratch": {"state": "active"}})
    return root


def prepare(run: Path) -> bool:
    """Return False for a finished run. Never restage a lost or legacy checkpoint."""
    record = load_run(run)
    if _sha256(run / "config.yaml") != record["config"]["sha256"]:
        raise ValueError("Recipe checksum differs")
    recipe = yaml.safe_load((run / "config.yaml").read_text())
    if "baselines" in recipe or recipe.get("experiment_kind") == "temporal_holdout":
        return True
    storage = record.get("kennel_scratch")
    if storage and storage["state"] == "retiring":
        validate_record(run, verify_hashes=False)
        _retire(run, record)
        return False
    if storage and storage["state"] in ("retired", "kept"):
        if record["status"] != "complete":
            raise ValueError("Finished checkpoint policy on an unfinished run")
        return False
    requested = os.environ.get("KENNEL_KEEP_CHECKPOINTS")
    if requested not in (None, "0", "1"):
        raise ValueError("KENNEL_KEEP_CHECKPOINTS must be 0 or 1")
    train = recipe.get("train", {})
    required = train.get("retain_terminal_checkpoint", False) or train.get("gradient_event_capture", False)
    keep = requested == "1" or required
    if storage:
        if storage["state"] not in ("staging", "active") or (requested is not None and keep != storage["keep"]):
            raise ValueError("Cannot change checkpoint retention on a requeue")
    else:
        if record["status"] == "complete":
            return False
        if (record["status"] not in ("planned", "submitted") or record.get("attempts")
                or any(os.path.lexists(run / name) for name in (*LINKS, "metrics.jsonl", "metadata.json"))):
            raise ValueError("Use the original launcher for an existing run; refusing to replace its state")
        validate_record(run, verify_hashes=False)
        root = _root(run, record, create=True)
        storage = {"root": str(root), "keep": keep, "state": "staging"}
        record = update_record(run, {"kennel_scratch": storage})
    _verify_links(run, record)
    if record["status"] == "complete":
        # Transformer training writes completion before the separate retention
        # step. Let the launcher finish that step if it was interrupted.
        if record.get("checkpoint_retention") or "test_mse" in json.loads((run / "completion.json").read_text()):
            finish(run)
            return False
    return True


def _retire(run: Path, record: dict) -> None:
    """Finish a previously verified retirement, including after a preemption."""
    storage = record["kennel_scratch"]
    step = storage["retiring_step"]
    if (storage["keep"] or record["status"] != "complete" or record.get("selected_checkpoint")
            or record.get("checkpoint_retention") != "none" or type(step) is not int or step < 0):
        raise ValueError("Invalid pending checkpoint retirement")
    root = _verify_links(run, record) / "checkpoints"
    target = root / str(step)
    if target.is_symlink() or any(item != target for item in root.iterdir()):
        raise ValueError(f"Unexpected checkpoint contents in {root}")
    if target.exists():
        shutil.rmtree(target)
    update_record(run, {"kennel_scratch": {"state": "retired", "retiring_step": None}})


def finish(run: Path) -> None:
    """Called only after a successful, full invocation. Preserve failures and pilots."""
    record = load_run(run)
    storage = record.get("kennel_scratch")
    if not storage or record["status"] != "complete" or storage["state"] != "active":
        return
    root = _verify_links(run, record)
    validate_record(run, verify_hashes=False)
    if _sha256(run / "config.yaml") != record["config"]["sha256"]:
        raise ValueError("Recipe checksum differs")
    if storage["keep"]:
        update_record(run, {"kennel_scratch": {"state": "kept"}})
        return
    if record.get("terminal_checkpoint") or record.get("diagnostic_checkpoints"):
        raise ValueError("Additional checkpoint dependencies require explicit retention")
    selected = record["selected_checkpoint"]
    step = selected["step"]
    if type(step) is not int or step < 0:
        raise ValueError("Invalid checkpoint step")
    directory = root / "checkpoints" / str(step)
    if (Path(selected["path"]) != directory or directory.is_symlink()
            or not selected.get("size_bytes") or list(directory.parent.iterdir()) != [directory]
            or any(path.is_symlink() for path in directory.rglob("*"))):
        raise ValueError("Unexpected checkpoint layout")
    # The growing log can still have the previous attempt's hash. Check only
    # finalized evidence here, before the launcher's EXIT trap seals the log.
    if _tree_descriptor(directory)["sha256"] != selected["sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    recipe = yaml.safe_load((run / "config.yaml").read_text())
    zero_shot = recipe.get("experiment_kind") == "zero_shot_forecast"
    required = [("metrics", "metrics.jsonl"), ("metadata", "metadata.json"), ("completion", "completion.json")]
    if not zero_shot:
        required.append(("best_validation", "best_validation.json"))
    for key, filename in required:
        if record[key]["sha256"] != _sha256(run / filename):
            raise ValueError(f"Invalid {key} before checkpoint retirement")
    best = None if zero_shot else json.loads((run / "best_validation.json").read_text())
    done = json.loads((run / "completion.json").read_text())
    total = recipe["optim"]["total_steps"]
    if (not zero_shot and best["step"] != step) or step > total or not (run / "metrics.jsonl").stat().st_size:
        raise ValueError("Missing metrics or inconsistent validation selection")
    if zero_shot:
        # The held-out benchmark is evaluated once on the terminal forecast model.
        rows = (run / "metrics.jsonl").read_text().splitlines()
        scores = done["scores"]
        if (done["status"] != "complete" or step != total or done["step"] != step
                or selected["role"] != "terminal" or json.loads(rows[-1])["step"] != step
                or scores["aggregate"]["count"] != 97 or len(scores["configs"]) != 97
                or not all(math.isfinite(row[k]) and row[k] >= 0
                           for row in [*scores["configs"].values(), scores["aggregate"]]
                           for k in ("point_mase_ratio", "median_mase_ratio", "wql"))):
            raise ValueError("Incomplete terminal zero-shot evaluation")
    elif "final_step" in done:
        # Transformer retention already checked terminal metrics and selected the best step.
        retention = json.loads((run / "retention.json").read_text())
        if (done["final_step"] != total or done["retained_best_checkpoint_step"] != step
                or retention != record["checkpoint_retention"]
                or retention["completion_sha256"] != record["completion"]["sha256"]
                or retention["best_checkpoint_step"] != step or retention["terminal_step"] != done["final_step"]):
            raise ValueError("Incomplete Transformer retention")
    else:
        rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        if (done["status"] != "complete" or done["best_step"] != step or done["step"] != total
                or rows[-1]["step"] != total or min(rows, key=lambda row: row["val_mse"])["step"] != step
                or not all(math.isfinite(done[key]) for key in ("test_mse", "test_mae"))):
            raise ValueError("Incomplete forecast evaluation")
    # Make the record durable before removing the only copy. Leave raw trainer
    # outputs (including the selected step and validation measurements) untouched.
    record = update_record(run, {
        "checkpoint_retention": "none", "selected_checkpoint": None,
        "retained_best_checkpoint_step": None, "retained_terminal_checkpoint_step": None,
        "diagnostic_checkpoints": [], "kennel_scratch": {"state": "retiring", "retiring_step": step},
    })
    _retire(run, record)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "finish"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        print("run" if prepare(args.run) else "done")
    else:
        finish(args.run)


if __name__ == "__main__":
    main()
