"""Replay static polynomial gradient events and identify the highest-gradient query."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import jax
import numpy as np
import yaml

from scaffolds.records import _sha256, _tree_descriptor
from scaffolds.transformer.configs.loader import load_config
from scaffolds.transformer.data.packed import PackedBatchIterator
from scaffolds.transformer.training.checkpointing import state_sha256
from scaffolds.transformer.training.coefficient_fit import restore_parent
from scaffolds.transformer.training.polynomial_gradient_probe import make_probe
from scaffolds.transformer.training.query_dynamics import measure_batch
from scaffolds.transformer.training.metrics import write_json_atomic


def rms(value):
    return float(np.sqrt(np.mean(np.square(value.astype(np.float64)))))


def row_record(rows, spec, monitored, start):
    layer = monitored.index(spec["layer"])
    order = spec["order"]
    def get(name):
        return rows[name][layer, order, 0]
    visible = int(get("position")) + 1
    weights = get("attention_weight")[:visible]
    scores = get("score")[:visible]
    key = int(np.argmax(np.abs(get("key_bias_gradient")[:visible])))
    coefficients = get("coefficients").astype(np.float64)
    terms = coefficients * float(scores[key]) ** np.arange(len(coefficients))
    return {
        "layer": int(get("layer")), "head": int(get("head")), "order": int(get("order")),
        "sequence": start + int(get("sequence")), "position": visible - 1, "visible_keys": visible,
        "largest_key": key, "score": float(scores[key]), "weight": float(weights[key]),
        "terms": terms.tolist(), "terms_abs_sum": float(np.abs(terms).sum()),
        "raw_output_rms": rms(get("z")), "reconstructed_output_rms": rms(get("reconstructed_z")),
        "bias_gradient": float(get("bias")), "moment_dot_h": float(get("moment_dot_h")),
        "gradient_before_norm_rms": rms(get("h")), "gradient_after_norm_rms": rms(get("g")),
        "token_position_peer_rms": rms(rows["z"][layer, order, 1]),
    }


def evaluate(run, parent):
    recipe = yaml.safe_load((run / "config.yaml").read_text())["evaluation"]
    if parent.name != recipe["parent_run_id"]:
        raise ValueError("Incorrect parent run")
    if _sha256(parent / "config.yaml") != recipe["parent_config_sha256"]:
        raise ValueError("Parent recipe checksum differs")
    config = load_config(parent / "config.yaml")
    manifest = Path(config.data.train_manifest).resolve()
    if _sha256(manifest) != recipe["train_manifest_sha256"]:
        raise ValueError("Training manifest checksum differs")
    validated_manifest = (manifest, json.loads(manifest.read_text()))
    event_rows = [json.loads(line) for line in (parent / "gradient_events.jsonl").read_text().splitlines()]
    monitored = sorted({event["layer"] for event in recipe["events"]})
    collected = []
    probe = None
    for spec in recipe["events"]:
        update = spec["update"]
        event = next(e for e in event_rows if e["update"] == update)
        checkpoint = parent / "checkpoints" / "gradient_events" / str(update) / str(update-1)
        reference_path = parent / f"query_dynamics_queries_{update:06d}.npz"
        if _sha256(reference_path) != spec["reference_probe_sha256"] or (
                _tree_descriptor(checkpoint.parent)["sha256"] != spec["checkpoint_tree_sha256"]):
            raise ValueError(f"Source artifact checksum differs for {update}")
        if (event["pre_update_state_sha256"] != spec["pre_update_state_sha256"]
                or event["pre_update_step"] != spec["pre_update_step"]):
            raise ValueError(f"Wrong pre-update state for {update}")
        graph, params = restore_parent(config, checkpoint)
        if probe is None:
            probe = make_probe(graph, config.model, monitored_layers=monitored)
        batch = next(PackedBatchIterator(config.data.train_manifest, batch_size=config.data.batch_size,
                                         sequence_length=config.data.sequence_length, start_sequence=event["sequences"]["first"],
                                         validated_manifest=validated_manifest))
        batch_hash = hashlib.sha256(np.ascontiguousarray(batch).tobytes()).hexdigest()
        audit_hash = state_sha256(batch.reshape(-1, config.train.micro_batch_size, batch.shape[-1]))
        if audit_hash != event["batch_sha256"] or audit_hash != spec["batch_sha256"]:
            raise ValueError(f"Different batch at event {update}")
        micro = recipe["microbatch"]
        start = spec["candidate_sequence"] // micro * micro
        measured = jax.device_get(probe(params, batch[start:start + micro], micro / len(batch)))
        candidate = row_record(measured[2]["bias"], spec, monitored, start)
        print(json.dumps({"update": update, "candidate": candidate}), flush=True)
        with np.load(reference_path) as source:
            if source["train_batch_sha256"].item() != batch_hash:
                raise ValueError("Saved reference batch hash differs")
            shape = (spec["layer"], spec["head"], spec["order"])
            reference = dict(bias=float(source["train_direct_bias"][shape]),
                             peak=float(source["train_bias_peak"][shape]),
                             nll=float(source["train_nll"]))
        full = measure_batch(probe, params, batch)
        rows = {key.removeprefix("rows_bias_"): value for key, value in full.items() if key.startswith("rows_bias_")}
        row = row_record(rows, spec, monitored, 0)
        best = float(full["bias_peak"][shape])
        if row["head"] != spec["head"] or not np.isclose(abs(row["bias_gradient"]), best, rtol=1e-5):
            raise ValueError(f"Selected layer/order winner differs from target head at {update}")
        results = dict(update=update, pre_update_step=update-1, batch_sha256=audit_hash,
                       flat_token_sha256=batch_hash, **row,
                       full_coordinate_bias=float(full["direct_bias"][shape]), peak=best,
                       training_loss=event["loss"], replay_loss=float(full["nll"]),
                       full_coordinate_abs_sum=float(full["bias_abs"][shape]),
                       parent_probe=reference, parent_global_gradient_norm=event["gradient_norm_pre_clip"],
                       parent_running_median=event["running_median"], candidate_sequence=spec["candidate_sequence"])
        collected.append(results)
        print(json.dumps(results, allow_nan=False), flush=True)
        (run / "metrics.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in collected))
    write_json_atomic(run / "completion.json", {"status": "complete", "replayed_events": len(collected),
                                                "optimizer_updates": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--parent", required=True, type=Path)
    args = parser.parse_args()
    evaluate(args.run, args.parent)
