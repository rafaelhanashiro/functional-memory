"""Replay fixed held-out sequences and measure the signed attention contributions in native head activations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import yaml

from experiments.transformer_pp.evaluate_calibration_mean import sequence_nll
from experiments.transformer_pp.evaluate_per_position import sha256
from experiments.transformer_pp.signed_value_measures import signed_value_measures, summarize_signed_values
from scaffolds.records import _tree_descriptor, load_run
from scaffolds.transformer.attention.multihead import head_output_probe
from scaffolds.transformer.configs import Config
from scaffolds.transformer.configs.loader import _update_dataclass
from scaffolds.transformer.data.packed import PackedBatchIterator, load_packed_manifest
from scaffolds.transformer.training.coefficient_fit import restore_parent
from scaffolds.transformer.training.metrics import write_json_atomic


class HeadInputs:
    """Capture the actual operands and native aggregate, preserving all later layers' inputs."""

    def __init__(self):
        self.layers = []

    def before_norm(self, q, k, v, output, operands, gain, x):
        self.layers.append((q, k, v, operands["polynomial_coefficients"], gain, output))
        return output

    def after_norm(self, output):
        return output


def make_evaluator(graph):
    @jax.jit
    def evaluate_sequence(params, row):
        model = nnx.merge(graph, params)
        trace = HeadInputs()
        token = head_output_probe.set(trace)
        try:
            logits = model(row[:, :-1], deterministic=True)
        finally:
            head_output_probe.reset(token)
        if len(trace.layers) != model.config.num_layers:
            raise ValueError("Expected the production computation to visit every attention layer once")
        layers = jax.tree.map(lambda *arrays: jnp.stack(arrays), *trace.layers)

        def decompose(operands):
            q, k, v, c, gain, native = operands
            return signed_value_measures(q, k, v, c, gain, native_output=native,
                                         eps=model.config.rms_norm_eps,
                                         head_rms_prescale=model.config.attention_head_rms_prescale)

        return sequence_nll(logits, row), jax.lax.map(decompose, layers)

    return evaluate_sequence


def forward_config(path):
    # restore_parent needs the forward recipe, dtype and initialization seed. The child
    # optimizer and continuation mask are exclusive to the training branch.
    raw = yaml.safe_load(path.read_text())
    config = Config()
    inputs = {"model": raw["model"], "data": raw["data"],
              "train": {key: raw["train"][key] for key in ("dtype", "seed", "eval_batches")}}
    _update_dataclass(config, inputs, context=str(path))
    model = config.model
    if not (model.attention_backend == "mosaic" and model.attention_mechanism == "dot_product"
            and model.attention_coefficients == "learned" and model.attention_coefficient_conditioning == "static"
            and model.attention_coefficient_parameterization == "direct" and model.attention_coefficient_scale == "factorial"
            and model.attention_output_scaling == "head_rms_norm" and not model.attention_normalization
            and model.attention_score_bias == model.attention_score_prefactor == "none"
            and model.attention_score_transform == "identity" and not model.attention_forget_gate
            and model.attention_degree == 8 and model.num_heads == model.num_kv_heads
            and model.attention_polynomial_shift == "none" and config.train.dtype == "bfloat16"):
        raise ValueError("Expected the native unnormalized static polynomial fork with head RMSNorm")
    return config


def parent_inputs(parent, spec, recipe):
    config_file = parent / "config.yaml"
    metrics = parent / "metrics.jsonl"
    record = load_run(parent)
    selected = record["selected_checkpoint"]
    if (record["status"] != "complete" or sha256(config_file) != spec["parent_config_sha256"]
            or sha256(metrics) != spec["metrics_sha256"] or selected["sha256"] != spec["checkpoint_sha256"]
            or selected["step"] != spec["checkpoint_step"] or selected["validation_nll"] != spec["validation_nll"]):
        raise ValueError(f"Parent configuration, measurements or checkpoint identity changed for {parent.name}")
    checkpoint = Path(selected["path"])
    if not checkpoint.is_absolute():
        checkpoint = parent / "checkpoints" / str(selected["step"])
    if _tree_descriptor(checkpoint)["sha256"] != spec["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint files differ from the selected hash for {parent.name}")
    rows = [r for r in map(json.loads, metrics.read_text().splitlines())
            if r["event"] == "validation" and r["step"] == selected["step"]]
    row, = rows
    diag = row["attention_diagnostics"]
    if diag["sample"]["record_sha256"] != recipe["reference_row_sha256"]:
        raise ValueError(f"The original diagnostic sequence differs for {parent.name}")
    negative = sum(layer["negative_weight_count"] for layer in diag["layers"])
    entries = sum(layer["causal_entry_count"] for layer in diag["layers"])
    config = forward_config(config_file)
    if (config.data.sequence_length != recipe["context_length"] + 1
            or config.train.eval_batches * config.data.batch_size != recipe["validation_population"]
            or sha256(config.data.eval_manifest) != recipe["eval_manifest_sha256"]):
        raise ValueError("Held-out manifest, prefix size or context differs from the training comparison")
    return config, checkpoint.resolve(), negative / entries


def selected_rows(config, recipe):
    indices = recipe["sequence_indices"]
    if (recipe["microbatch"] != 1 or sorted(set(indices)) != indices or indices[0] != 0
            or indices[-1] >= recipe["validation_population"]):
        raise ValueError("Expected individual, distinct, increasing held-out rows, beginning at zero")
    manifest = load_packed_manifest(config.data.eval_manifest)
    rows = []
    for index in indices:
        batch = next(PackedBatchIterator(config.data.eval_manifest, batch_size=1, start_sequence=index,
                                         sequence_length=config.data.sequence_length, validated_manifest=manifest))
        digest = hashlib.sha256(batch.astype("<i4").tobytes()).hexdigest()
        if index == 0 and digest != recipe["reference_row_sha256"]:
            raise ValueError("Row zero does not reproduce the training diagnostic sequence")
        rows.append((index, batch, digest))
    return rows


def run_evaluation(run, parent_runs):
    recipe = yaml.safe_load((run / "config.yaml").read_text())["evaluation"]
    if set(recipe["models"]) != {"prefix", "trainable", "frozen"}:
        raise ValueError("The diagnostic requires all three fork checkpoints")
    device, = jax.devices()
    if device.platform != "gpu":
        raise ValueError("Native Mosaic replay requires one GPU")
    artifact_root = Path(yaml.safe_load((run.parents[1] / "sweep.yaml").read_text())["artifact_root"])
    canonical_runs = artifact_root / "experiments" / "transformer_pp" / "runs"
    metadata = {"device_kind": device.device_kind, "eval_manifest_sha256": recipe["eval_manifest_sha256"],
                "context_length": recipe["context_length"], "sequence_indices": recipe["sequence_indices"],
                "statistic_axes": ["layer", "head"], "models": {}}
    summaries = {}
    rows = None
    output = run / "metrics.jsonl.tmp"
    with output.open("w") as results:
        for role, spec in recipe["models"].items():
            parent = parent_runs / spec["parent_run_id"]
            if not (parent / "record.json").is_file():
                parent = canonical_runs / spec["parent_run_id"]
            print(f"Validating {role}, {parent.name}, step {spec['checkpoint_step']}", flush=True)
            config, checkpoint, reference_fraction = parent_inputs(parent, spec, recipe)
            if rows is None:
                rows = selected_rows(config, recipe)
            graph, params = restore_parent(config, checkpoint)
            evaluate_sequence = make_evaluator(graph)
            metadata["models"][role] = {**spec, "checkpoint_path": str(checkpoint), "config_path": str(parent / "config.yaml")}
            statistics, losses = [], []
            for ordinal, (index, batch, digest) in enumerate(rows):
                loss, per_head = jax.device_get(evaluate_sequence(params, jnp.asarray(batch)))
                # lax.map stacked the layers; the single packed row is axis 1.
                per_head = {key: value[:, 0, :] for key, value in per_head.items()}
                if not np.isfinite(loss).all() or not all(np.isfinite(v).all() for v in per_head.values()):
                    raise FloatingPointError(f"Invalid numerical output at {role}, held-out row {index}")
                entry = {"condition": role, "parent_run_id": parent.name, "checkpoint_step": spec["checkpoint_step"],
                         "sequence_index": index, "sequence_sha256": digest, "native_sequence_nll": float(loss[0]),
                         "sufficient_statistics": {key: values.tolist() for key, values in per_head.items()}}
                results.write(json.dumps(entry, allow_nan=False, separators=(",", ":")) + "\n")
                statistics.append(per_head)
                losses.append(entry["native_sequence_nll"])
                if ordinal == 0 or (ordinal + 1) % 8 == 0:
                    print(f"{role}: {ordinal + 1}/{len(rows)} sequences", flush=True)
            all_stats = {key: np.stack([st[key] for st in statistics]) for key in statistics[0]}
            summaries[role] = {"overall": summarize_signed_values(all_stats),
                               "reference_sequence": summarize_signed_values(statistics[0]),
                               "reference_logged_negative_entry_fraction": reference_fraction,
                               "by_layer": [summarize_signed_values({k: v[:, layer] for k, v in all_stats.items()})
                                            for layer in range(config.model.num_layers)],
                               "per_sequence_nll_mean": float(np.mean(losses))}
            print(f"{role}: {json.dumps(summaries[role]['overall'], allow_nan=False)}", flush=True)
            del params, graph
    output.replace(run / "metrics.jsonl")
    write_json_atomic(run / "metadata.json", metadata)
    write_json_atomic(run / "completion.json",
                      {"status": "complete", "optimizer_updates": 0, "evaluation_sequences": len(rows),
                       "evaluation_tokens_per_checkpoint": len(rows) * recipe["context_length"], "summaries": summaries})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--parent-runs", type=Path, required=True)
    args = parser.parse_args()
    run_evaluation(args.run.resolve(), args.parent_runs.resolve())
