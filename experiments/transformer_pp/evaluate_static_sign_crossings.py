"""Measure first-token weight signs on both sides of recorded static optimizer updates."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import yaml

from experiments.transformer_pp.evaluate_query_sign_crossing import capture, describe, first_token_forward
from scaffolds.records import capture_artifacts
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.data.packed import PackedBatchIterator
from scaffolds.transformer.training.checkpointing import state_sha256
from scaffolds.transformer.training.loop import accumulated_train_step
from scaffolds.transformer.training.state import create_state


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def coordinate_agreement(parent, event_spec, coordinates):
    update = event_spec["update"]
    archive = parent / event_spec["update_archive"]
    if file_sha256(archive) != event_spec["update_archive_sha256"]:
        raise ValueError(f"Update archive mismatch at {update}")
    agreement = {}
    with np.load(archive) as data:
        (row,) = np.flatnonzero(data["steps"] == update)
        for name, replayed in zip(("bias_grad", "bias_delta"), coordinates, strict=True):
            recorded = data[name][row]
            difference = replayed.astype(np.float64) - recorded
            agreement[name] = dict(exact=bool(np.array_equal(replayed, recorded)),
                                   max_abs=float(np.abs(difference).max()),
                                   relative_l2=float(np.linalg.norm(difference) / np.linalg.norm(recorded)))
    return agreement


def replay(run, parent, config, event_spec, template, forward, validated_manifest):
    update = event_spec["update"]
    if "checkpoint_relative_path" in event_spec:
        checkpoint = parent / event_spec["checkpoint_relative_path"]
        descriptor = capture_artifacts(parent, checkpoint_directory=checkpoint)["selected_checkpoint"]
        if descriptor["sha256"] != event_spec["checkpoint_tree_sha256"]:
            raise ValueError(f"Ordinary checkpoint tree mismatch at {update}")
        event = dict(event_spec)
        event.setdefault("sequences", {"first": (update - 1) * config.data.batch_size})
        event.setdefault("microbatch_layout", {"global_micro_batch_size": config.train.micro_batch_size})
        event["source_commit"] = json.loads((parent / "record.json").read_text())["source_commit"]
    else:
        event_dir = parent / "checkpoints" / "gradient_events" / str(update)
        event = json.loads((event_dir / "event.json").read_text())
        checkpoint = event_dir / str(update - 1)
        for key in ("pre_update_state_sha256", "batch_sha256"):
            if event_spec[key] != event[key]:
                raise ValueError(f"Recorded event differs from frozen {key}")
    with ocp.StandardCheckpointer() as checkpointer:
        state = checkpointer.restore(checkpoint / "default", target={"state": template})["state"]
    state_hash = state_sha256(state)
    if int(state.step) != update - 1 or state_hash != (event.get("pre_update_state_sha256") or state_hash):
        raise ValueError(f"Pre-update state does not match update {update}")
    iterator = PackedBatchIterator(config.data.train_manifest, batch_size=config.data.batch_size,
                                   sequence_length=config.data.sequence_length, start_sequence=event["sequences"]["first"],
                                   validated_manifest=validated_manifest)
    sequences = np.asarray(next(iterator))
    micro = event["microbatch_layout"]["global_micro_batch_size"]
    batch = sequences.reshape(-1, micro, sequences.shape[-1])
    rng = jax.random.fold_in(jax.random.PRNGKey(config.train.seed), update)
    if state_sha256(batch) != event["batch_sha256"] or state_sha256(rng) != event["rng_sha256"]:
        raise ValueError(f"Training inputs do not match update {update}")

    inputs = jnp.asarray(batch)
    print(f"update {update}: capture on verified pre-update state and original tokens", flush=True)
    before = capture(forward, state.params, inputs)
    updated, loss, numerical, _, coordinates = accumulated_train_step(
        state, inputs, jax.random.split(rng, len(batch)), check_all_gradients=True,
        collect_telemetry=True, query_gradient_dynamics=True,
    )
    grad_norm = float(numerical[1])
    match = coordinate_agreement(parent, event_spec, np.asarray(coordinates))
    print(f"update {update}: replayed gradient norm {grad_norm}, recorded {event['gradient_norm_pre_clip']}, "
          f"static coefficients {match}", flush=True)
    after = capture(forward, updated.params, inputs)
    target = (event_spec["layer"], event_spec.get("sequence", event_spec.get("candidate_sequence")), event_spec["head"]) if "layer" in event_spec else (0, 0, 0)
    summary, arrays = describe(before, after, math.sqrt(config.model.rms_norm_eps), sequences[:, 0], target)
    if "layer" not in event_spec:
        summary["target"] = None
    reference_rms = event_spec.get("reference_native_rms")
    summary.update(step=update, parent=parent.name, source_commit=event["source_commit"],
                   device=jax.devices()[0].device_kind, slurm_job=os.environ.get("SLURM_JOB_ID"),
                   pre_state_sha256=state_hash, batch_sha256=event["batch_sha256"],
                   identical_batch_rng=True, loss=float(loss), logged_loss=event.get("loss"), gradient_norm=grad_norm,
                   logged_gradient_norm=event["gradient_norm_pre_clip"], updated_parameter_norm=float(numerical[2]),
                   logged_updated_parameter_norm=event.get("updated_parameter_norm"),
                   clip_scale=min(1., config.optim.grad_clip_norm / grad_norm),
                   logged_clip_scale=event["gradient_clip_scale"], coord_comparison=match,
                   reference_target_native_rms=reference_rms)
    np.savez_compressed(run / f"rows_{update:06d}.npz", first_token_id=sequences[:, 0],
                        v_before=before[0], z_before=before[1], y_before=before[2],
                        v_after=after[0], z_after=after[1], y_after=after[2], **arrays)
    (run / f"summary_{update:06d}.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    def compact_row(entry):
        if entry is None:
            return None
        return dict(layer=entry["layer"], sequence=entry["sequence_in_batch"], head=entry["head"],
                    weight_before=entry["weight_before"], weight_after=entry["weight_after"],
                    rms_before=entry["rms_before"], rms_after=entry["rms_after"],
                    output_cosine=entry["normalized_cosine"])
    groups = summary["groups"]
    saturated = groups["10.0"]
    print(f"update {update}: target {summary['target']}, groups {groups}", flush=True)
    return dict(update=update, kind="ordinary" if "checkpoint_relative_path" in event_spec else "spike",
                global_gradient_norm=summary["logged_gradient_norm"], replay_gradient_norm=grad_norm,
                clip_scale=summary["logged_clip_scale"], replay_clip_scale=summary["clip_scale"],
                total=summary["rows_total"], flips=groups["0.0"]["crossings"], saturated_both=saturated["eligible"],
                saturated_flips=saturated["crossings"], saturation_floor_multiple=10, floor_rms=summary["floor_rms"],
                event_row=compact_row(summary["target"]), saturated_example=compact_row(saturated["example"]),
                coord_comparison=match)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("parent", type=Path)
    args = parser.parse_args()
    run, parent = args.run.resolve(), args.parent.resolve()
    recipe = yaml.safe_load((run / "config.yaml").read_text())["evaluation"]
    if parent.name != recipe["parent_run_id"] or file_sha256(parent / "config.yaml") != recipe["parent_config_sha256"]:
        raise ValueError("Static parent recipe mismatch")
    config = load_config(parent / "config.yaml")
    if (len(jax.devices()) != 1 or "H100" not in jax.devices()[0].device_kind
            or config.model.attention_coefficient_conditioning != "static" or config.optim.coefficient_penalty):
        raise ValueError("Replay requires the single-H100 static diagnostic recipe")
    manifest = Path(config.data.train_manifest).resolve()
    if file_sha256(manifest) != recipe["train_manifest_sha256"]:
        raise ValueError("Training manifest mismatch")
    template = create_state(config, jax.random.PRNGKey(config.train.seed))
    forward = first_token_forward(template.graphdef)
    if recipe["epsilon"] != config.model.rms_norm_eps or recipe["saturation_floor_multiple"] != 10 or recipe["position"] != 0:
        raise ValueError("Unsupported normalization threshold or token position")
    validated_manifest = (manifest, json.loads(manifest.read_text()))
    with (run / "metrics.jsonl").open("w") as stream:
        for event in [*recipe["events"], recipe["ordinary"]]:
            row = replay(run, parent, config, event, template, forward, validated_manifest)
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()


if __name__ == "__main__":
    main()
