"""A run continued on its own schedule: every parameter and Adam moment of a pinned mid-run state, the parent's
warmup-and-cosine clock, and optionally the parent's next batches left out (continuation.skipped_sequences).

The parent is a tiny unnormalized exp model trained by the trainer itself. Its state after PIN_STEP updates is
pinned apart from its checkpoints, as a gradient-event capture holds a pre-update state, and the parent then trains
to completion. Each child continues the pinned state to the parent's total_steps.
"""

import copy
from dataclasses import replace
import hashlib
import json
import shutil

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.records import _tree_descriptor
from scaffolds.transformer.configs import ContinuationConfig, validate_config
from scaffolds.transformer.data.packed import PackedBatchIterator
from scaffolds.transformer.tests.packed_fixtures import PackedSequenceWriter
from scaffolds.transformer.tests.test_continuation import assert_equal_tree
from scaffolds.transformer.tests.test_training import tiny_config
from scaffolds.transformer.training import loop
from scaffolds.transformer.training.checkpointing import restore_state, state_sha256
from scaffolds.transformer.training.continuation import initialize_continuation_state
from scaffolds.transformer.training.state import create_state

TOTAL_STEPS = 6
PIN_STEP = 3
BATCH = 4


def _rows(manifest, start, count=BATCH):
    return next(PackedBatchIterator(manifest, batch_size=count, sequence_length=5, start_sequence=start))


def _metrics(config):
    return [json.loads(line) for line in (config.train.workdir / "metrics.jsonl").read_text().splitlines()]


def _state(config, path):
    return restore_state(path, create_state(config, jax.random.PRNGKey(config.train.seed)))


@pytest.fixture
def parent_run(tmp_path):
    """A completed exp parent on a warmup-cosine schedule and its pinned state after PIN_STEP updates."""
    parent = tiny_config(tmp_path / "parent")
    parent.model = replace(parent.model, attention_degree=None, attention_normalization=False,
                           attention_backend="blocked", attention_output_scaling="head_rms_norm",
                           attention_exp_shift="row_max", attention_head_rms_prescale="max_abs",
                           qk_norm=True, qk_norm_type="rms_norm", qk_norm_sharing="per_layer",
                           qk_norm_head_scale=True)
    parent.optim.learning_rate, parent.optim.min_learning_rate = 1e-2, 1e-3
    parent.optim.warmup_steps, parent.optim.total_steps = 1, TOTAL_STEPS
    parent.optim.grad_clip_norm, parent.optim.weight_decay = 1.0, 0.1
    parent.data.source = "packed"
    for split, count in (("train", 64), ("eval", 4)):
        writer = PackedSequenceWriter(tmp_path / split, sequence_length=5, num_sequences=count, shard_sequences=8)
        rng = np.random.default_rng(1 if split == "train" else 2)
        writer.write(rng.integers(0, 16, size=(count, 5)))
        setattr(parent.data, f"{split}_manifest", str(writer.finish()))
    loop.run_training(parent, stop_after_step=PIN_STEP)
    pinned = tmp_path / "pinned" / str(PIN_STEP)
    shutil.copytree(parent.train.workdir / "checkpoints" / str(PIN_STEP), pinned)
    loop.run_training(parent)
    return parent, pinned


def child_config(parent_run, path, *, skipped_sequences=0, preserve=True):
    parent, pinned = parent_run
    workdir = parent.train.workdir
    config = copy.deepcopy(parent)
    config.train.workdir, config.train.checkpoint_dir = path, None
    config.continuation = ContinuationConfig(
        parent_config=str(workdir / "config.yaml"),
        parent_config_sha256=hashlib.sha256((workdir / "config.yaml").read_bytes()).hexdigest(),
        parent_checkpoint=str(pinned), parent_checkpoint_sha256=_tree_descriptor(pinned)["sha256"],
        parent_data_identity_sha256=hashlib.sha256((workdir / "data_identity.json").read_bytes()).hexdigest(),
        parent_step=PIN_STEP, preserve_all_parameters=preserve, skipped_sequences=skipped_sequences)
    return config


@pytest.mark.parametrize("skipped", (0, BATCH))
def test_child_starts_from_the_pinned_state_on_the_parents_clock(parent_run, tmp_path, skipped):
    parent, pinned = parent_run
    config = child_config(parent_run, tmp_path / "child", skipped_sequences=skipped)
    validate_config(config)
    state, audit = initialize_continuation_state(config)
    expected = _state(parent, pinned)
    assert int(state.step) == PIN_STEP
    assert_equal_tree(state.params, expected.params)
    assert state_sha256(state.opt_state) == state_sha256(expected.opt_state)
    assert audit["backbone_optimizer_count"] == PIN_STEP and audit["new_coefficient_optimizer_count"] is None
    assert audit["data_start_sequence"] == skipped + PIN_STEP * BATCH


def test_child_without_a_skip_reproduces_the_parents_run(parent_run, tmp_path):
    parent, _ = parent_run
    config = child_config(parent_run, tmp_path / "child")
    result = loop.run_training(config, audit_checkpoint=True)
    assert result["start_step"] == PIN_STEP and result["data_start_sequence"] == PIN_STEP * BATCH
    terminal = parent.train.workdir / "checkpoints" / str(TOTAL_STEPS)
    child = _state(config, config.train.workdir / "checkpoints" / str(TOTAL_STEPS))
    assert int(child.step) == TOTAL_STEPS
    assert state_sha256(child) == state_sha256(_state(parent, terminal))
    parent_rows = {row["step"]: row for row in _metrics(parent) if row.get("event") == "validation"}
    child_rows = {row["step"]: row for row in _metrics(config) if row.get("event") == "validation"}
    assert child_rows[PIN_STEP]["continuation_updates"] == 0
    for step in range(PIN_STEP + 1, TOTAL_STEPS + 1):
        if step in parent_rows:
            for key in ("learning_rate", "validation_nll"):
                assert child_rows[step][key] == parent_rows[step][key]


def test_skipping_child_reads_the_parents_later_batches_on_its_schedule(parent_run, tmp_path):
    parent, pinned = parent_run
    config = child_config(parent_run, tmp_path / "child", skipped_sequences=BATCH)
    result = loop.run_training(config, stop_after_step=PIN_STEP + 2, audit_checkpoint=True)
    first_sequence = BATCH + PIN_STEP * BATCH
    assert result["start_step"] == PIN_STEP and result["data_start_sequence"] == first_sequence
    manifest = parent.data.train_manifest
    # Update PIN_STEP + 1 reads the parent's update PIN_STEP + 2 batch, micro-batched alike.
    first = np.asarray(_rows(manifest, first_sequence), np.int32).reshape(2, 2, 5)
    assert result["checkpoint_audit"]["first_update"]["batch_sha256"] == state_sha256(jnp.asarray(first))
    continuation = json.loads((config.train.workdir / "continuation.json").read_text())
    assert continuation["data_start_sequence"] == first_sequence
    # The same two updates by hand from the pinned state, on the parent's update clock.
    reference = _state(parent, pinned)
    rng = jax.random.PRNGKey(config.train.seed)
    for step in (PIN_STEP + 1, PIN_STEP + 2):
        batches = jnp.asarray(np.asarray(_rows(manifest, BATCH + (step - 1) * BATCH), np.int32).reshape(2, 2, 5))
        reference, *_ = loop.accumulated_train_step(reference, batches,
                                                    jax.random.split(jax.random.fold_in(rng, step), 2))
    trained = _state(config, config.train.workdir / "checkpoints" / str(PIN_STEP + 2))
    assert int(trained.step) == PIN_STEP + 2
    for a, b in zip(jax.tree.leaves(trained.params), jax.tree.leaves(reference.params), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)
    parent_rates = {row["step"]: row["learning_rate"] for row in _metrics(parent) if row.get("event") == "validation"}
    child_rates = {row["step"]: row["learning_rate"] for row in _metrics(config) if row.get("event") == "validation"}
    assert child_rates[PIN_STEP + 1] == parent_rates[PIN_STEP + 1]
    metadata = json.loads((config.train.workdir / "metadata.json").read_text())
    assert metadata["next_train_sequence"] == first_sequence + 2 * BATCH
    # A resumption restores the child's own checkpoint and keeps the shifted cursor.
    resumed = loop.run_training(config, audit_checkpoint=True)
    assert resumed["restored_step"] == PIN_STEP + 2
    assert resumed["data_start_sequence"] == BATCH + (PIN_STEP + 2) * BATCH


def test_child_on_the_parents_schedule_keeps_its_whole_optim_recipe(parent_run, tmp_path):
    for change in ({"total_steps": TOTAL_STEPS + 1}, {"learning_rate": 2e-2}, {"warmup_steps": 2}):
        config = child_config(parent_run, tmp_path / "child")
        config.optim = replace(config.optim, **change)
        validate_config(config)
        with pytest.raises(ValueError, match="keeps the parent's whole optim recipe"):
            initialize_continuation_state(config)


def test_own_schedule_and_skip_rules(parent_run, tmp_path):
    config = child_config(parent_run, tmp_path / "child", preserve=False)
    with pytest.raises(ValueError, match="constant learning rate with zero warmup"):
        validate_config(config)
    for skipped in (-BATCH, BATCH + 1, True):
        config = child_config(parent_run, tmp_path / "child", skipped_sequences=skipped)
        with pytest.raises(ValueError, match="non-negative multiple of data.batch_size"):
            validate_config(config)
    config = child_config(parent_run, tmp_path / "child", skipped_sequences=BATCH)
    config.continuation = replace(config.continuation, optimizer="fresh", data_start_sequence=PIN_STEP * BATCH)
    with pytest.raises(ValueError, match="skips parent batches; a fork starts at data_start_sequence"):
        validate_config(config)
    config = child_config(parent_run, tmp_path / "child", skipped_sequences=BATCH)
    config.optim = replace(config.optim, warmup_steps=0, min_learning_rate=config.optim.learning_rate)
    config.continuation = replace(config.continuation, preserve_all_parameters=False)
    with pytest.raises(ValueError, match="skips parent batches"):
        validate_config(config)
    config = child_config(parent_run, tmp_path / "child")
    config.continuation = ContinuationConfig(skipped_sequences=BATCH)
    with pytest.raises(ValueError, match="Incomplete continuation specification"):
        validate_config(config)


@pytest.mark.parametrize("preserve", (True, False))
def test_only_a_child_preserving_every_parameter_continues_a_transformed_score(parent_run, tmp_path, preserve):
    config = child_config(parent_run, tmp_path / "child", preserve=preserve)
    config.model = replace(config.model, attention_degree=4, attention_exp_shift="none",
                           attention_coefficients="learned", attention_coefficient_sharing="per_head",
                           attention_coefficient_conditioning="query", attention_coefficient_activation="tanh",
                           attention_coefficient_kernel_weight_decay=True, attention_score_transform="softplus",
                           attention_score_prefactor="exp", attention_coefficient_parameterization="sum_of_squares")
    if not preserve:
        config.optim = replace(config.optim, warmup_steps=0, min_learning_rate=config.optim.learning_rate)
        with pytest.raises(ValueError, match="not qualified with a score transform"):
            validate_config(config)
    else:
        validate_config(config)
        # A fork of every parameter restarts AdamW: it is not the parent's run, and stays refused.
        fork = replace(config, continuation=replace(config.continuation, optimizer="fresh",
                                                    data_start_sequence=PIN_STEP * BATCH))
        with pytest.raises(ValueError, match="not qualified with a score transform"):
            validate_config(fork)
