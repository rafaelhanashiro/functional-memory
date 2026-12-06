"""Capture every layer's attention scores and weight functions from trained models and coefficient-oracle fits.

A trained run forwards from its validation-best checkpoint; a coefficient-oracle fit replays its selected
coefficient table on its frozen parent. A wrapper around the attention core keeps, for the first sequence of the
pinned fitting batch and every layer, the queries and keys the core receives and the weight it applies to a score
s: w(s) = f(s) sum_r c_r phi(s)^r, with phi the score transform (the identity or softplus) and f the prefactor
(1 or e^s). Fixed Taylor coefficients are c_r = 1/r!, and the exponential is f = e^s with c = [1]. The core's
output, recomputed in FP32 from these operands, must match the kernel's own row by row, and a trained run's
recorded validation NLL or a fit's recorded per-sequence NLL must replay. A recipe may name another attention
backend, the blocked reference, for a GPU that cannot run the models' own kernels: every model then runs on it, and
the checks hold against its output. Parameters and checkpoints are read-only; no optimizer exists.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import UTC, datetime
import fcntl
import functools
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import tensorstore as ts
import yaml

from experiments.transformer_pp.evaluate_per_position import per_position_nll, sha256, verify_checkpoint
from scaffolds.launch.frozen import changes, frozen_hash
from scaffolds.records import capture_artifacts, load_run, regenerate_index, update_record
from scaffolds.transformer.attention import multihead
from scaffolds.transformer.attention.backends.selection import resolve_attention_backend
from scaffolds.transformer.data.packed import PackedBatchIterator
from scaffolds.transformer.training.coefficient_fit import parent_config, restore_parent

ROOT = Path(__file__).resolve().parents[2]
STUDY = Path(__file__).resolve().parent
# Core arguments the weight function accounts for. The core receiving any other argument is refused.
COVERED = {"backend", "attention_degree", "attention_normalization", "quadratic_mode", "polynomial_coefficients",
           "query_polynomial_coefficients", "attention_coefficient_activation", "return_diagnostics", "dropout",
           "deterministic", "rngs", "weights_dtype", "blocked_implementation", "score_transform", "score_prefactor"}


def write(path: Path, content: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content)
    temporary.replace(path)


def coefficient_table(checkpoint: Path, step: int) -> np.ndarray:
    """A fit's first coefficient chunk, in effective monomial coefficients c_r."""
    identity = json.loads((checkpoint / "coefficient_identity.json").read_text())
    if identity["coordinates"] != "effective_monomial_c" or identity["step"] != step:
        raise ValueError(f"Unexpected coefficient checkpoint {checkpoint}: {identity}")
    store = {"driver": "zarr", "kvstore": {"driver": "ocdbt", "path": "coefficients.0",
                                           "base": {"driver": "file", "path": f"{checkpoint / 'best'}/"}}}
    return np.asarray(ts.open(store, open=True, read=True).result().read().result())


def weight_function(kwargs: dict, heads: int):
    """The core's weight: (the first sequence's coefficients [T or 1, H, m+1], transform, prefactor)."""
    uncovered = sorted(name for name, value in kwargs.items() if value is not None and name not in COVERED)
    if (uncovered or kwargs.get("attention_normalization", True) or kwargs.get("quadratic_mode") != "fixed"
            or kwargs.get("return_diagnostics")):
        raise ValueError(f"The weight function does not cover this attention call (arguments {uncovered})")
    transform = kwargs.get("score_transform", "identity")
    prefactor = kwargs.get("score_prefactor", "none")
    if transform not in ("identity", "softplus") or prefactor not in ("none", "exp"):
        raise ValueError(f"Unsupported score functions: {transform}, {prefactor}")
    if kwargs.get("query_polynomial_coefficients") is not None:
        coefficients = kwargs["query_polynomial_coefficients"][0]
    elif kwargs.get("polynomial_coefficients") is not None:
        coefficients = kwargs["polynomial_coefficients"][None]
    elif kwargs.get("attention_degree") is not None:
        taylor = [1 / math.factorial(order) for order in range(kwargs["attention_degree"] + 1)]
        coefficients = jnp.broadcast_to(jnp.asarray(taylor), (1, heads, len(taylor)))
    elif transform == "identity" and prefactor == "none":
        coefficients, prefactor = jnp.ones((1, heads, 1)), "exp"
    else:
        raise ValueError("An exponential with score functions is not covered")
    return coefficients.astype(jnp.float32), transform, prefactor


def capture(graph, params, tokens, *, layers: int, heads: int, query_coefficients=None):
    """Per-sequence NLL, the weight function, and every layer's first-sequence operands and core output."""
    native = multihead.attention_core
    functions = []

    def forward(params, tokens, query_coefficients):
        captured = []

        def core(q, k, v, **kwargs):
            output = native(q, k, v, **kwargs)
            if isinstance(output, tuple):
                raise ValueError("A shifted core output is not covered")
            coefficients, transform, prefactor = weight_function(kwargs, heads)
            functions.append((transform, prefactor))
            captured.append((q[0], k[0], v[0], output[0], coefficients))
            return output

        overrides = {} if query_coefficients is None else {"query_coefficients": query_coefficients}
        with patch.object(multihead, "attention_core", core):
            logits = nnx.merge(graph, params)(tokens[:, :-1], deterministic=True, **overrides)
        if len(captured) != layers:
            raise ValueError(f"Expected {layers} attention calls, traced {len(captured)}")
        nll = optax.softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), tokens[:, 1:]).mean(axis=1)
        return nll, captured

    nll, captured = jax.jit(forward)(params, jnp.asarray(tokens), query_coefficients)
    if len(set(functions)) != 1:
        raise ValueError(f"The layers apply different score functions: {sorted(set(functions))}")
    return np.asarray(nll, dtype=np.float64), captured, functions[0]


@functools.partial(jax.jit, static_argnames=("transform", "prefactor"))
def row_errors(q, k, v, output, coefficients, *, transform, prefactor):
    """RMS difference per query and head between the core's output and its FP32 recomputation, both at unit RMS."""
    q, k, v = (array.astype(jnp.float32) for array in (q, k, v))
    scores = jnp.einsum("thd,ihd->hti", q, k, precision=jax.lax.Precision.HIGHEST) / math.sqrt(q.shape[-1])
    causal = jnp.tril(jnp.ones(scores.shape[1:], dtype=bool))
    z = jax.nn.softplus(scores) if transform == "softplus" else scores
    table = jnp.swapaxes(coefficients, 0, 1)[:, :, None, :]
    weight = jnp.zeros_like(z)
    for order in reversed(range(coefficients.shape[-1])):
        weight = weight * z + table[..., order]
    if prefactor == "exp":
        # e^(s - m_t), with m_t the causal row maximum: a positive factor per row, which the unit RMS removes.
        top = jnp.max(jnp.where(causal, scores, -jnp.inf), axis=-1, keepdims=True)
        weight = weight * jnp.exp(scores - top)
    recomputed = jnp.einsum("hti,ihd->thd", jnp.where(causal, weight, 0.0), v, precision=jax.lax.Precision.HIGHEST)

    def unit(rows):
        return rows / jnp.sqrt(jnp.mean(jnp.square(rows), axis=-1, keepdims=True))

    return jnp.sqrt(jnp.mean(jnp.square(unit(recomputed) - unit(output.astype(jnp.float32))), axis=-1))


def run_diagnostic(run: Path) -> None:
    record = load_run(run)
    if record["status"] == "complete":
        raise ValueError(f"{run.name} already completed")
    config_file = run / "config.yaml"
    if sha256(config_file) != record["config"]["sha256"]:
        raise ValueError("Diagnostic recipe changed")
    recipe = yaml.safe_load(config_file.read_text())["diagnostic"]
    data = recipe["data"]
    if sha256(data["manifest"]) != data["manifest_sha256"]:
        raise ValueError("Validation manifest changed")
    devices = jax.devices()
    if len(devices) != 1 or devices[0].platform != "gpu" or recipe["gpu"] not in devices[0].device_kind:
        raise ValueError(f"The capture runs on exactly one {recipe['gpu']} GPU, not {devices}")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if modified := changes(ROOT, commit, STUDY.name, "transformer"):
        raise ValueError(f"Diagnostic source differs from its commit: {modified}")

    # Every model's recipe and backend before any restore, so a GPU that cannot run one fails at once.
    models = []
    for fit in recipe["fits"]:
        fit_dir = STUDY / "runs" / fit["run_id"]
        fit_record = load_run(fit_dir)
        selected, source = fit_record["selected_checkpoint"], fit_record["source_checkpoint"]
        parent_file = STUDY / "runs" / fit_record["parent_run_id"] / "config.yaml"
        pins = {"config": (sha256(fit_dir / "config.yaml"), fit["config_sha256"]),
                "recorded replay": (sha256(fit_dir / "batch_functional_probe.json"), fit["replay_sha256"]),
                "checkpoint": (selected["sha256"], fit["checkpoint_sha256"]),
                "parent": (fit_record["parent_run_id"], fit["parent_run_id"]),
                "parent config": (sha256(parent_file), fit["parent_config_sha256"]),
                "parent checkpoint": (source["sha256"], fit["parent_checkpoint_sha256"])}
        if changed := [name for name, (actual, pinned) in pins.items() if actual != pinned]:
            raise ValueError(f"The {fit['role']} fit changed: {changed}")
        models.append({**fit, "source": "coefficient_oracle_fit", "config": parent_config(parent_file),
                       "restore": source, "checkpoints": [selected, source], "table": selected})
    for model in recipe["models"]:
        model_dir = STUDY / "runs" / model["run_id"]
        selected = load_run(model_dir)["selected_checkpoint"]
        pins = {"config": (sha256(model_dir / "config.yaml"), model["config_sha256"]),
                "checkpoint": (selected["sha256"], model["checkpoint_sha256"]),
                "step": (selected["step"], model["checkpoint_step"]),
                "validation NLL": (selected["validation_nll"], model["validation_nll"])}
        if changed := [name for name, (actual, pinned) in pins.items() if actual != pinned]:
            raise ValueError(f"The {model['role']} run changed: {changed}")
        models.append({**model, "source": "trained", "config": parent_config(model_dir / "config.yaml"),
                       "restore": selected, "checkpoints": [selected]})
    backends = {}
    for model in models:
        if backend := recipe.get("attention_backend"):
            model["config"] = replace(model["config"], model=replace(model["config"].model, attention_backend=backend))
        config = model["config"]
        if (Path(config.data.eval_manifest).resolve() != Path(data["manifest"]).resolve()
                or config.data.sequence_length != data["sequence_length"]):
            raise ValueError(f"The {model['role']} model reads other data")
        backends[model["role"]] = resolve_attention_backend(config.model, dtype=config.train.dtype)
        if backends[model["role"]] != config.model.attention_backend:
            raise ValueError(f"The {model['role']} model resolves another backend: {backends[model['role']]}")

    runtime = {"started_utc": datetime.now(UTC).isoformat(), "source_commit": commit,
               "frozen_execution_sha256": frozen_hash(ROOT, commit, STUDY.name, "transformer"),
               "slurm_job_id": os.getenv("SLURM_JOB_ID"), "partition": os.getenv("SLURM_JOB_PARTITION"),
               "node": os.uname().nodename, "gpu_type": devices[0].device_kind, "gpu_count": 1,
               "resolved_attention_backends": backends, "optimizer_updates": 0}
    update_record(run, {"status": "running", "runtime": runtime, "attempts": [*record.get("attempts", []), runtime]})
    sequences, tolerance = recipe["replay_sequences"], recipe["replay_nll_tolerance"]
    rows = next(iter(PackedBatchIterator(data["manifest"], batch_size=data["batch_size"],
                                         sequence_length=data["sequence_length"])))
    if hashlib.sha256(rows.astype(np.int32).tobytes()).hexdigest() != data["batch_sha256"]:
        raise ValueError("The fitting batch differs from the pinned batch")
    positions = data["sequence_length"] - 1
    verified, metrics = set(), []
    for model in models:
        role, config = model["role"], model["config"]
        for checkpoint in model["checkpoints"]:
            if checkpoint["path"] not in verified:
                verify_checkpoint({"checkpoint_path": checkpoint["path"], "checkpoint_files": checkpoint["files"]})
                verified.add(checkpoint["path"])
        layers, heads = config.model.num_layers, config.model.num_heads
        query_coefficients = None
        if model["source"] == "coefficient_oracle_fit":
            table = coefficient_table(Path(model["table"]["path"]), model["checkpoint_step"])
            if table.ndim == 3:  # One static [layer, head, order] table for every sequence and position.
                table = np.broadcast_to(table[None, :, None], (sequences, table.shape[0], positions, *table.shape[1:]))
            table = table[:sequences]
            if table.shape[:4] != (sequences, layers, positions, heads):
                raise ValueError(f"Unexpected {role} coefficient table shape {table.shape}")
            query_coefficients = jnp.swapaxes(jnp.asarray(table), 0, 1)
        print(f"Capturing {role} ({model['run_id']}, backend {backends[role]})", flush=True)
        graph, params = restore_parent(config, Path(model["restore"]["path"]))
        nll, captured, (transform, prefactor) = capture(graph, params, rows[:sequences], layers=layers, heads=heads,
                                                        query_coefficients=query_coefficients)
        errors = np.stack([np.asarray(row_errors(*operands, transform=transform, prefactor=prefactor))
                           for operands in captured])
        if captured[0][0].dtype != jnp.bfloat16:
            raise ValueError(f"The {role} core receives {captured[0][0].dtype} queries, not bfloat16")
        archive = f"operands_{role}.npz"
        coefficients = np.stack([np.asarray(operands[4]) for operands in captured])
        temporary = run / f"{archive}.tmp"
        with temporary.open("wb") as stream:
            # Queries and keys keep their bfloat16 bits.
            np.savez(stream, q=np.stack([np.asarray(operands[0]).view(np.uint16) for operands in captured]),
                     k=np.stack([np.asarray(operands[1]).view(np.uint16) for operands in captured]),
                     coefficients=coefficients)
        temporary.replace(run / archive)
        row = {"role": role, "run_id": model["run_id"], "source": model["source"],
               "checkpoint_step": model["checkpoint_step"], "attention_backend": backends[role],
               "score_transform": transform, "score_prefactor": prefactor, "degree": coefficients.shape[-1] - 1,
               "coefficients": "per_query" if coefficients.shape[1] > 1 else "static",
               "captured_sequence": 0, "layers": layers, "heads": heads, "positions": positions, "archive": archive,
               "replay_nll": nll.tolist(),
               "output_row_error": {"median": float(np.median(errors)), "p99": float(np.quantile(errors, .99)),
                                    "max": float(errors.max())}}
        if model["source"] == "coefficient_oracle_fit":
            probe = json.loads((STUDY / "runs" / model["run_id"] / "batch_functional_probe.json").read_text())
            recorded = np.asarray(probe["measurements"]["fitted_raw"]["per_sequence_nll"][:sequences])
            row |= {"parent_run_id": model["parent_run_id"], "recorded_nll": recorded.tolist(),
                    "replay_max_abs_nll_error": float(np.max(np.abs(nll - recorded)))}
            if not row["replay_max_abs_nll_error"] <= tolerance:
                raise ValueError(f"The {role} replay differs from its recorded NLL: {row}")
        del captured
        if not np.isfinite(errors).all() or not row["output_row_error"]["median"] <= recipe["output_row_error_median"]:
            raise ValueError(f"The {role} weight function does not reproduce the core's output: {row}")
        if model["source"] == "trained":
            validation = recipe["validation"]
            curve = per_position_nll(graph, params, data["manifest"], sequence_length=data["sequence_length"],
                                     sequences=config.train.eval_batches * config.data.batch_size,
                                     microbatch=validation["microbatch"])
            row |= {"validation_nll": float(curve.mean()), "recorded_validation_nll": model["validation_nll"],
                    "validation_sequences": config.train.eval_batches * config.data.batch_size}
            row["validation_absolute_error"] = abs(row["validation_nll"] - model["validation_nll"])
            if not row["validation_absolute_error"] <= validation["nll_tolerance"]:
                raise ValueError(f"The {role} validation NLL does not replay: {row}")
        metrics.append(row)
        print(json.dumps(row), flush=True)
        write(run / "metrics.jsonl", "".join(json.dumps(item, allow_nan=False) + "\n" for item in metrics))
        del graph, params
        gc.collect()
        jax.clear_caches()
    write(run / "completion.json", json.dumps({
        "status": "complete", "models": [row["role"] for row in metrics],
        "max_output_row_error_median": max(row["output_row_error"]["median"] for row in metrics)}, indent=2) + "\n")
    update_record(run, {**capture_artifacts(run), "status": "complete"})
    regenerate_index(STUDY)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    run = parser.parse_args().run.resolve()
    # Record writers lock the directory. A separate file lock excludes duplicate captures.
    descriptor = os.open(run / "config.yaml", os.O_RDWR)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_diagnostic(run)
    finally:
        os.close(descriptor)


if __name__ == "__main__":
    main()
