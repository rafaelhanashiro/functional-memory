"""Use tiny disposable state and real filesystem links, never a Slurm allocation."""
import fcntl
import json
from pathlib import Path
import subprocess

import pytest

from scaffolds.launch import kennel_checkpoints as policy
from scaffolds.records import capture_artifacts, create_run, load_run, update_record, validate_record

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    folder = tmp_path / "scratch"
    folder.mkdir()
    monkeypatch.setattr(policy, "SCRATCH", folder)
    monkeypatch.setattr(policy, "_check_mount", lambda _: None)
    monkeypatch.delenv("KENNEL_KEEP_CHECKPOINTS", raising=False)
    return folder


def allocate(tmp_path, study="electricity", **train):
    return create_run(tmp_path / "repo" / "experiments" / study,
                      {"train": train, "optim": {"total_steps": 20}})


def complete(run, *, transformer=False, test_mse=0.125):
    best = {"step": 10, "val_mse": 0.15}
    rows = [best, {"step": 20, "val_mse": 0.16}]
    (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "best_validation.json").write_text(json.dumps(best))
    (run / "metadata.json").write_text("{}")
    done = {"status": "complete", "best_step": 10, "step": 20, "test_mse": test_mse, "test_mae": 0.2}
    if transformer:
        done = {"final_step": 20, "retained_best_checkpoint_step": 10}
    (run / "completion.json").write_text(json.dumps(done))
    folder = run / "checkpoints/10"
    folder.mkdir()
    (folder / "weights").write_bytes(b"validation best")
    record = capture_artifacts(run, folder)
    record["selected_checkpoint"]["step"] = 10
    if transformer:
        retention = {"completion_sha256": record["completion"]["sha256"], "best_checkpoint_step": 10,
                     "terminal_step": 20}
        (run / "retention.json").write_text(json.dumps(retention))
        record["checkpoint_retention"] = retention
    update_record(run, {"status": "complete", **record})
    return folder


@pytest.mark.parametrize("study", ["electricity", "etth1", "transformer_pp"])
def test_requeue_and_verified_disposal(tmp_path, scratch, study):
    run = allocate(tmp_path, study)
    recipe = (run / "config.yaml").read_bytes()
    assert policy.prepare(run)
    for name in policy.LINKS:
        assert (run / name).resolve() == scratch / "functional-memory" / study / run.name / name
        assert (run / name).stat().st_mode & 0o077 == 0
    update_record(run, {"status": "running"})
    state = run / "checkpoints/restart"
    state.write_bytes(b"latest")
    policy.finish(run)
    assert policy.prepare(run) and state.read_bytes() == b"latest"
    state.unlink()
    best = complete(run, transformer=study == "transformer_pp")
    assert load_run(run)["selected_checkpoint"]["path"] == str(best.resolve())
    evidence = {p: p.read_bytes() for p in run.glob("*.json*") if p.name != "record.json"}
    policy.finish(run)
    assert not best.exists()
    assert not policy.prepare(run)
    record = load_run(run)
    assert record["checkpoint_retention"] == "none" and record["selected_checkpoint"] is None
    assert validate_record(run)["unavailable"] == []
    assert (run / "config.yaml").read_bytes() == recipe
    assert all(p.read_bytes() == data for p, data in evidence.items())


@pytest.mark.parametrize("setting", ["canonical", "retain_terminal_checkpoint", "gradient_event_capture"])
def test_keep_is_pinned_even_on_requeue(tmp_path, scratch, setting, monkeypatch):
    if setting == "canonical":
        monkeypatch.setenv("KENNEL_KEEP_CHECKPOINTS", "1")
    run = allocate(tmp_path, **({} if setting == "canonical" else {setting: True}))
    policy.prepare(run)
    monkeypatch.delenv("KENNEL_KEEP_CHECKPOINTS", raising=False)
    assert policy.prepare(run)
    best = complete(run)
    policy.finish(run)
    assert best.exists() and load_run(run)["kennel_scratch"]["state"] == "kept"
    assert not policy.prepare(run)


def test_no_adoption_of_legacy_or_misdirected_state(tmp_path, scratch):
    run = allocate(tmp_path)
    (run / "checkpoints").mkdir()
    with pytest.raises(ValueError, match="original launcher"):
        policy.prepare(run)
    run = allocate(tmp_path)
    policy.prepare(run)
    best = complete(run)
    target = best.parent.resolve()
    best.parent.unlink()
    best.parent.symlink_to(tmp_path)
    for action in (policy.prepare, policy.finish):
        with pytest.raises(ValueError, match="redirected"):
            action(run)
    assert (target / "10/weights").is_file()


def test_missing_scratch_never_creates_an_empty_restart(tmp_path, scratch):
    run = allocate(tmp_path)
    policy.prepare(run)
    (run / "checkpoints").resolve().rmdir()
    with pytest.raises(ValueError, match="unsafe"):
        policy.prepare(run)
    assert not (run / "checkpoints").exists()


def test_interrupted_initial_staging(tmp_path, scratch, monkeypatch):
    run = allocate(tmp_path)
    symlink = Path.symlink_to

    def interrupt(path, *args, **kwargs):
        if path.name == ".runtime":
            raise InterruptedError
        symlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "symlink_to", interrupt)
        with pytest.raises(InterruptedError):
            policy.prepare(run)
    assert load_run(run)["kennel_scratch"]["state"] == "staging"
    assert (run / "checkpoints").is_symlink()
    assert policy.prepare(run)
    assert (run / ".runtime").is_symlink()
    assert load_run(run)["kennel_scratch"]["state"] == "active"


def test_requeue_cannot_override_retention(tmp_path, scratch, monkeypatch):
    run = allocate(tmp_path)
    policy.prepare(run)
    monkeypatch.setenv("KENNEL_KEEP_CHECKPOINTS", "1")
    with pytest.raises(ValueError, match="Cannot change"):
        policy.prepare(run)


def test_requeue_after_evaluation_before_cleanup(tmp_path, scratch):
    run = allocate(tmp_path)
    policy.prepare(run)
    best = complete(run)
    assert not policy.prepare(run)
    assert not best.exists()


@pytest.mark.parametrize("recipe", [{"baselines": ["ridge"]}, {"experiment_kind": "temporal_holdout"}])
def test_control_or_evaluation_has_no_restart_state(tmp_path, scratch, recipe):
    run = create_run(tmp_path / "repo" / "experiments" / "etth1", recipe)
    assert policy.prepare(run)
    assert "kennel_scratch" not in load_run(run)
    assert not list(scratch.iterdir())


def test_reject_storage_on_worktree_filesystem(tmp_path, monkeypatch):
    monkeypatch.setattr(policy, "SCRATCH", tmp_path)
    with pytest.raises(ValueError, match="mounted separately"):
        policy.prepare(allocate(tmp_path))


@pytest.mark.parametrize("bad", ["hash", "test", "metrics", "extra", "failure"])
def test_do_not_delete_without_a_verified_success(tmp_path, scratch, bad):
    run = allocate(tmp_path)
    policy.prepare(run)
    best = complete(run, test_mse=float("nan") if bad == "test" else 0.2)
    if bad == "hash":
        (best / "weights").write_bytes(b"corrupt")
    elif bad == "metrics":
        (run / "metrics.jsonl").write_text("")
    elif bad == "extra":
        (best.parent / "unexpected").mkdir()
    if bad == "failure":
        update_record(run, {"status": "numerical_failure"})
        policy.finish(run)
    else:
        with pytest.raises(ValueError):
            policy.finish(run)
    assert best.exists() and load_run(run)["selected_checkpoint"]


def test_requeue_after_interrupted_cleanup(tmp_path, scratch, monkeypatch):
    run = allocate(tmp_path)
    policy.prepare(run)
    best = complete(run)
    with monkeypatch.context() as patch:
        def interrupt(_):
            raise InterruptedError
        patch.setattr(policy.shutil, "rmtree", interrupt)
        with pytest.raises(InterruptedError):
            policy.finish(run)
    assert best.exists() and load_run(run)["kennel_scratch"]["state"] == "retiring"
    assert not policy.prepare(run)
    assert not best.exists()


def test_links_are_ignored_and_the_recipe_remains_visible(tmp_path, scratch):
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / ".gitignore").write_bytes((ROOT / ".gitignore").read_bytes())
    run = allocate(tmp_path)
    policy.prepare(run)
    paths = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard"],
                                    cwd=repo, text=True).splitlines()
    assert str((run / "config.yaml").relative_to(repo)) in paths
    assert all(str((run / name).relative_to(repo)) not in paths for name in policy.LINKS)


def test_concurrent_submission_cannot_prepare(tmp_path):
    command = f'source {ROOT}/scaffolds/launch/kennel_checkpoints.sh\nkennel_prepare_checkpoints false "$1"'
    with (tmp_path / "training.log").open("a") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        result = subprocess.run(["bash", "-ec", command, "lock", str(tmp_path)],
                                text=True, capture_output=True)
    assert result.returncode and "Another job owns" in result.stderr


@pytest.mark.parametrize("count", [96, 97])
def test_held_out_forecasts_require_full_benchmark(tmp_path, scratch, count):
    run = create_run(tmp_path / "repo" / "experiments" / "time_series_bea",
                     {"experiment_kind": "zero_shot_forecast", "train": {}, "optim": {"total_steps": 20}})
    assert policy.prepare(run)
    (run / "metrics.jsonl").write_text('{"step": 20}\n')
    (run / "metadata.json").write_text("{}")
    metrics = dict(point_mase_ratio=.8, median_mase_ratio=.81, wql=.15)
    scores = {"aggregate": dict(count=count, **metrics), "configs": {str(i): metrics for i in range(count)}}
    (run / "completion.json").write_text(json.dumps({"step": 20, "status": "complete", "scores": scores}))
    folder = run / "checkpoints/20"
    folder.mkdir()
    (folder / "weights").write_bytes(b"terminal")
    record = capture_artifacts(run, folder)
    record["selected_checkpoint"].update(step=20, role="terminal")
    update_record(run, {"status": "complete", **record})
    if count == 97:
        policy.finish(run)
        assert not folder.exists() and load_run(run)["checkpoint_retention"] == "none"
    else:
        with pytest.raises(ValueError, match="Incomplete terminal"):
            policy.finish(run)
        assert folder.exists()
