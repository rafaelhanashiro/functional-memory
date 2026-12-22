"""Read-only replay inputs for the four-substep split query run."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp

from scaffolds.transformer.configs import load_config
from scaffolds.transformer.data.loaders import make_train_iterator
from scaffolds.transformer.data.packed import load_packed_manifest, manifest_fingerprint
from scaffolds.transformer.training.checkpointing import restore_state, state_sha256
from scaffolds.transformer.training.coefficient_release import schedule_count
from scaffolds.transformer.training.state import create_state


RUN = "r28dc68b54473"
RECIPE = "43dcf6851d681866d3c9565e619ca8599acbdd4edfe07b3fa5caeafcd96191cd"


@lru_cache(maxsize=1)
def _eval_manifest(path):
    return load_packed_manifest(path)


def eval_manifest(config):
    """Check all held-out shards once per replay process."""
    return _eval_manifest(Path(config.data.eval_manifest).resolve())


@lru_cache(maxsize=1)
def _train_manifest(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=None)
def _verify_shard(path, expected):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"Training shard checksum mismatch: {path}")


def training_batches(config, update):
    """Read one outer update, checking each touched training shard once."""
    data = config.data
    first = (update - 1) * data.batch_size
    path = Path(data.train_manifest).resolve()
    manifest = _train_manifest(path)
    for shard in manifest["shards"]:
        start = shard["sequence_start"]
        if start < first + data.batch_size and start + shard["num_sequences"] > first:
            _verify_shard(path.parent / shard["path"], shard["sha256"])
    batch = next(make_train_iterator(data, start_sequence=first, validated_manifest=(path, manifest)))
    return jnp.asarray(batch.reshape(-1, config.train.micro_batch_size, data.sequence_length))


@lru_cache(maxsize=1)
def _template(path):
    # Both restores use the same static optimizer functions and graph for JIT reuse.
    config = load_config(path)
    return config, create_state(config, jax.random.PRNGKey(config.train.seed))


def load_inputs(parent: Path, update: int):
    """Restore state k-1 and the exact packed batch and random draws for update k."""
    parent = Path(parent).resolve()
    recipe = parent / "config.yaml"
    record = json.loads((parent / "record.json").read_text())
    if (record["run_id"] != RUN or record["config"]["sha256"] != RECIPE
            or hashlib.sha256(recipe.read_bytes()).hexdigest() != RECIPE):
        raise ValueError("Expected the archived split query recipe")
    capture = parent / "checkpoints" / "gradient_events" / str(update)
    event = json.loads((capture / "event.json").read_text())
    with (parent / "gradient_events.jsonl").open() as log:
        if not any(json.loads(line) == event for line in log if line.strip()):
            raise ValueError(f"Capture {update} does not match the gradient event log")
    if (event["event"] != "gradient_spike" or event["update"] != update or event["pre_update_step"] != update - 1
            or event["source_commit"] != record["source_commit"]
            or event["frozen_execution_sha256"] != record["frozen_execution_sha256"]):
        raise ValueError(f"Wrong archived event identity for update {update}")

    config, template = _template(recipe)
    data = config.data
    layout = event["microbatch_layout"]
    if (event["seed"] != config.train.seed or event["device_count"] != 1 or jax.device_count() != 1
            or event["attention_backend"] != config.model.attention_backend
            or layout["global_micro_batch_size"] != config.train.micro_batch_size
            or layout["global_batch_size"] != data.batch_size
            or event["sequences"] != {"first": (update - 1) * data.batch_size, "end": update * data.batch_size}):
        raise ValueError("Replay layout differs from the saved update")
    identity = json.loads((parent / "data_identity.json").read_text())
    if (identity != event["data_identity"] or identity["batch_size"] != data.batch_size
            or identity["sequence_length"] != data.sequence_length
            or identity["train_manifest_sha256"] != manifest_fingerprint(data.train_manifest)
            or identity["eval_manifest_sha256"] != manifest_fingerprint(data.eval_manifest)):
        raise ValueError("Replay data differ from the training data")

    batches = training_batches(config, update)
    rng = jax.random.fold_in(jax.random.PRNGKey(config.train.seed), update)
    if (len(batches) != layout["grad_accum_steps"] or state_sha256(batches) != event["batch_sha256"]
            or state_sha256(rng) != event["rng_sha256"]):
        raise ValueError(f"Training batch or random key mismatch at update {update}")
    state = restore_state(capture / str(update - 1), template)
    if (int(state.step) != update - 1 or int(schedule_count(state.opt_state.backbone)) != update - 1
            or int(schedule_count(state.opt_state.coefficients)) != config.optim.coefficient_substeps * (update - 1)
            or state_sha256(state) != event["pre_update_state_sha256"]):
        raise ValueError(f"Pre-update state or optimizer clock mismatch at update {update}")
    evidence = {k: event[k] for k in (
        "update", "pre_update_step", "source_commit", "frozen_execution_sha256", "device_kind", "attempt_id",
        "pre_update_state_sha256", "batch_sha256", "rng_sha256", "sequences", "data_identity", "learning_rate",
        "loss", "gradient_norm_pre_clip", "updated_parameter_norm", "running_median", "gradient_clip_scale",
    )}
    evidence.update(config_sha256=RECIPE, replay_device_kind=jax.devices()[0].device_kind)
    return config, state, batches, jax.random.split(rng, len(batches)), evidence
