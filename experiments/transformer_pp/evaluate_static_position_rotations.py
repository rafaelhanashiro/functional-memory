"""Replay a static polynomial update and measure motion of native head outputs at every position."""
from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import yaml

from experiments.transformer_pp.evaluate_static_sign_crossings import coordinate_agreement, file_sha256
from scaffolds.records import capture_artifacts
from scaffolds.transformer.attention.multihead import head_output_probe
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.data.packed import PackedBatchIterator
from scaffolds.transformer.training.checkpointing import state_sha256
from scaffolds.transformer.training.loop import accumulated_train_step
from scaffolds.transformer.training.state import create_state


SPACES = ("raw", "normalized")
THRESHOLDS = (5, 30, 90, 150, 175)
QUANTILES = (.50, .90, .95, .99, .999, .9999)
QUANTILE_NAMES = ("p50", "p90", "p95", "p99", "p99.9", "p99.99")


class HeadEndpoints:
    def __init__(self):
        self.raw = []
        self.normalized = []

    def before_norm(self, q, k, v, z, operands, gain, x):
        self.raw.append(z)
        return z

    def after_norm(self, y):
        self.normalized.append(y)
        return y


def make_forward(graph):
    @jax.jit
    def forward(params, inputs):
        trace = HeadEndpoints()
        marker = head_output_probe.set(trace)
        try:
            nnx.merge(graph, params)(inputs, deterministic=True)
        finally:
            head_output_probe.reset(marker)
        return tuple(zip(trace.raw, trace.normalized, strict=True))
    return forward


def direction_and_rms(x):
    x = x.astype(jnp.float32)
    largest = jnp.max(jnp.abs(x), axis=-1, keepdims=True)
    scaled = x / jnp.where(largest > 0, largest, 1)
    length = jnp.linalg.norm(scaled, axis=-1, keepdims=True)
    unit = scaled / jnp.where(length > 0, length, 1)
    rms = largest[..., 0] * (length[..., 0] / math.sqrt(x.shape[-1]))
    return unit, rms


def compare_vectors(a, b):
    first, first_rms = direction_and_rms(a)
    second, second_rms = direction_and_rms(b)
    valid = (first_rms > 0) & (second_rms > 0)
    difference = jnp.linalg.norm(first - second, axis=-1)
    together = jnp.linalg.norm(first + second, axis=-1)
    angles = jnp.rad2deg(2 * jnp.arctan2(difference, together))
    return jnp.where(valid, angles, jnp.nan), first_rms, second_rms


@jax.jit
def compare_layer(old, new):
    raw, rms0, rms1 = compare_vectors(old[0], new[0])
    normalized, _, _ = compare_vectors(old[1], new[1])
    displacement = jnp.sqrt(jnp.mean(jnp.square(old[1].astype(jnp.float32) - new[1].astype(jnp.float32)), axis=-1))
    return raw, normalized, rms0, rms1, displacement


def position_groups(time):
    yield "all", 0, time - 1
    yield "later", 1, time - 1
    yield "first", 0, 0
    start = 1
    while start < time:
        end = min(2 * start, time) - 1
        yield str(start) if start == end else f"{start}_{end}", start, end
        start *= 2


def rows_by_position(values):
    return np.moveaxis(values, 1, 0).reshape(values.shape[1], -1)


class Angles:
    def __init__(self, scratch, space, shape):
        time, layers, sequences, heads = shape
        self.space = space
        self.values = np.memmap(scratch / f"{space}.f32", mode="w+", shape=shape, dtype=np.float32)
        count_fields = ("total", "valid", "undefined", "below_floor_either", "zero_raw_before", "zero_raw_after",
                        *(f"gt_{t}" for t in THRESHOLDS), "gt_90_both_above_floor", "gt_90_both_saturated")
        self.counts = {key: np.zeros(time, np.int64) for key in count_fields}
        self.maxima = np.full(time, -np.inf, np.float32)
        self.maximum_row = [None] * time
        self.heads = heads

    def append(self, layer, sequence_start, angles, rms0, rms1, displacement, floor):
        batch, time, heads = angles.shape
        self.values[:, layer, sequence_start:sequence_start + batch, :] = angles.transpose(1, 0, 2)
        valid = np.isfinite(angles)
        small = (rms0 < floor) | (rms1 < floor)
        counts = self.counts
        counts["total"] += batch * heads
        counts["valid"] += valid.sum(axis=(0, 2))
        counts["undefined"] += (~valid).sum(axis=(0, 2))
        counts["below_floor_either"] += (small & valid).sum(axis=(0, 2))
        counts["zero_raw_before"] += (rms0 == 0).sum(axis=(0, 2))
        counts["zero_raw_after"] += (rms1 == 0).sum(axis=(0, 2))
        for threshold in THRESHOLDS:
            counts[f"gt_{threshold}"] += (angles > threshold).sum(axis=(0, 2))
        counts["gt_90_both_above_floor"] += ((angles > 90) & ~small).sum(axis=(0, 2))
        counts["gt_90_both_saturated"] += ((angles > 90) & (rms0 >= 10*floor) & (rms1 >= 10*floor)).sum(axis=(0, 2))
        position_rows = rows_by_position(np.where(valid, angles, -np.inf))
        winner = position_rows.argmax(axis=1)
        maximum = position_rows[np.arange(time), winner]
        for pos in np.flatnonzero(maximum > self.maxima):
            seq, head = divmod(int(winner[pos]), self.heads)
            idx = seq, pos, head
            self.maximum_row[pos] = dict(layer=layer, sequence=sequence_start + seq, head=head, position=int(pos),
                                         rms_before=float(rms0[idx]), rms_after=float(rms1[idx]),
                                         normalized_change_rms=float(displacement[idx]))
        np.maximum(self.maxima, maximum, out=self.maxima)

    def emit(self, csv_writer, metrics):
        for pos in range(self.values.shape[0]):
            csv_writer.writerow(dict(space=self.space, position=pos,
                                     **{k: int(v[pos]) for k, v in self.counts.items()}))
        for name, first, end in position_groups(self.values.shape[0]):
            sl = slice(first, end + 1)
            counts = {k: int(v[sl].sum()) for k, v in self.counts.items()}
            angles = np.asarray(self.values[sl]).ravel().copy()
            if counts["undefined"]:
                angles = angles[np.isfinite(angles)]
            quantiles = np.quantile(angles, QUANTILES, overwrite_input=True) if angles.size else [None]*len(QUANTILES)
            pos = first + int(np.argmax(self.maxima[sl]))
            result = dict(group=name, space=self.space, start_position=first, end_position=end, **counts,
                          quantiles_deg={k: float(v) if v is not None else None
                                         for k, v in zip(QUANTILE_NAMES, quantiles, strict=True)},
                          max_deg=float(self.maxima[pos]) if angles.size else None, maximum_row=self.maximum_row[pos])
            metrics.write(json.dumps(result, allow_nan=False) + "\n")
            if name in ("first", "later"):
                print(json.dumps(result), flush=True)


def reference_check(file, measurements):
    summaries = {}
    with np.load(file) as archive:
        for space, field in (("raw", "z"), ("normalized", "y")):
            before, after = (archive[f"{field}_{side}"].astype(np.float64) for side in ("before", "after"))
            old, new = (v / np.linalg.norm(v, axis=-1, keepdims=True) for v in (before, after))
            expected = np.degrees(2 * np.arctan2(np.linalg.norm(old - new, axis=-1), np.linalg.norm(old + new, axis=-1)))
            actual = np.asarray(measurements[space].values[0])
            error = np.abs(actual - expected)
            def coordinates(mask):
                return [[int(i) for i in idx] for idx in np.argwhere(mask)]
            summaries[space] = dict(archive_gt_90=int((expected > 90).sum()), capture_gt_90=int((actual > 90).sum()),
                                    shared_gt_90=int(((expected > 90) & (actual > 90)).sum()),
                                    capture_only=coordinates((actual > 90) & (expected <= 90)),
                                    archive_only=coordinates((expected > 90) & (actual <= 90)),
                                    angle_error_median_deg=float(np.nanmedian(error)),
                                    angle_error_max_deg=float(np.nanmax(error)),
                                    archive_extremes=[
                                        dict(layer=int(l), sequence=int(s), head=int(h), reference_deg=float(expected[l,s,h]),
                                             measured_deg=float(actual[l,s,h]))
                                        for l,s,h in np.argwhere(expected > 90)])
    return summaries


def evaluate(run, parent):
    recipe = yaml.safe_load((run / "config.yaml").read_text())["evaluation"]
    step = recipe["ordinary"]
    if parent.name != recipe["parent_run_id"] or file_sha256(parent / "config.yaml") != recipe["parent_config_sha256"]:
        raise ValueError("Historical model recipe changed")
    config = load_config(parent / "config.yaml")
    if (len(jax.devices()) != 1 or "H100" not in jax.devices()[0].device_kind
            or config.model.attention_coefficient_conditioning != "static" or config.model.rms_norm_eps != recipe["epsilon"]):
        raise ValueError("Expected the historical static model on a single H100")
    checkpoint = parent / step["checkpoint_relative_path"]
    if capture_artifacts(parent, checkpoint_directory=checkpoint)["selected_checkpoint"]["sha256"] != step["checkpoint_tree_sha256"]:
        raise ValueError("Checkpoint tree changed")
    manifest = Path(config.data.train_manifest)
    if file_sha256(manifest) != recipe["train_manifest_sha256"]:
        raise ValueError("Training corpus manifest changed")
    old_capture = parent.parent / recipe["sign_run_id"] / recipe["sign_file"]
    if file_sha256(old_capture) != recipe["sign_archive_sha256"]:
        raise ValueError("Reference first-token captures changed")
    template = create_state(config, jax.random.PRNGKey(config.train.seed))
    with ocp.StandardCheckpointer() as loader:
        state = loader.restore(checkpoint / "default", target={"state": template})["state"]
    if int(state.step) != step["pre_update_step"]:
        raise ValueError("Incorrect pre-update state")
    tokens = np.asarray(next(PackedBatchIterator(manifest, batch_size=config.data.batch_size,
        sequence_length=config.data.sequence_length, start_sequence=step["sequences"]["first"],
        validated_manifest=(manifest, json.loads(manifest.read_text())))))
    batches = tokens.reshape(-1, config.train.micro_batch_size, tokens.shape[-1])
    rng = jax.random.fold_in(jax.random.PRNGKey(config.train.seed), step["update"])
    if state_sha256(batches) != step["batch_sha256"] or state_sha256(rng) != step["rng_sha256"]:
        raise ValueError("Training batch or RNG changed")
    with np.load(old_capture) as archive:
        if not np.array_equal(archive["first_token_id"], tokens[:,0]):
            raise ValueError("Reference first tokens do not match")
    inputs = jnp.asarray(batches)
    print("Training update on restored optimizer state and original inputs", flush=True)
    updated, loss, numerical, _, coordinates = accumulated_train_step(
        state, inputs, jax.random.split(rng, len(batches)), check_all_gradients=True,
        collect_telemetry=True, query_gradient_dynamics=True)
    replay = dict(step=step["update"], first_sequence=step["sequences"]["first"], loss=float(loss),
                  gradient_norm=float(numerical[1]), archived_gradient_norm=step["gradient_norm_pre_clip"],
                  coefficient_update_agreement=coordinate_agreement(parent, step, np.asarray(coordinates)))
    print(json.dumps(replay), flush=True)
    forward = make_forward(template.graphdef)
    count, time = tokens.shape[0], tokens.shape[1] - 1
    shape = time, config.model.num_layers, count, config.model.num_heads
    with tempfile.TemporaryDirectory() as scratch:
        data = {space: Angles(Path(scratch), space, shape) for space in SPACES}
        for n, micro in enumerate(inputs):
            old = forward(state.params, micro[:, :-1])
            new = forward(updated.params, micro[:, :-1])
            for layer, (a, b) in enumerate(zip(old, new, strict=True)):
                raw, normalized, r0, r1, displacement = jax.device_get(compare_layer(a, b))
                if not all(np.isfinite(x).all() for x in (r0, r1, displacement)):
                    raise ValueError("Nonfinite head output in native forward")
                for space, angles in zip(SPACES, (raw, normalized), strict=True):
                    data[space].append(layer, n * len(micro), angles, r0, r1, displacement, math.sqrt(recipe["epsilon"]))
            del old, new
            print(f"Captured both endpoints on {n+1}/{len(inputs)} microbatches", flush=True)
        replay["position_zero"] = reference_check(old_capture, data)
        (run / "position_zero_check.json").write_text(json.dumps(replay, indent=2, allow_nan=False) + "\n")
        with (run / "position_angles.csv").open("w", newline="") as table, (run / "metrics.jsonl").open("w") as metrics:
            writer = csv.DictWriter(table, fieldnames=["space", "position", *data["raw"].counts], lineterminator="\n")
            writer.writeheader()
            for values in data.values():
                values.emit(writer, metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("parent", type=Path)
    args = parser.parse_args()
    evaluate(args.run.resolve(), args.parent.resolve())
