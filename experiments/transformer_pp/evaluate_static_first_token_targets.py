"""Read the two historical static spike rows in the attribution probe's microbatch."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import yaml

from experiments.transformer_pp.evaluate_query_sign_crossing import first_token_forward, describe
from experiments.transformer_pp.evaluate_static_sign_crossings import coordinate_agreement, file_sha256
from scaffolds.transformer.attention.multihead import head_output_probe
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.data.packed import PackedBatchIterator
from scaffolds.transformer.training.checkpointing import state_sha256
from scaffolds.transformer.training.loop import accumulated_train_step, cross_entropy_loss
from scaffolds.transformer.training.polynomial_gradient_probe import HeadTrace, selected_geometry, stored_bias_contributions
from scaffolds.transformer.training.state import create_state


class EndpointTrace(HeadTrace):
    def __init__(self, perturbations):
        super().__init__(perturbations)
        self.normalized = []

    def after_norm(self, y):
        self.normalized.append(y[:, 0].astype(jnp.float32))
        return super().after_norm(y)


def attribution_probe(graph, model, monitored):
    """Static path of the archived loss/gradient probe, retaining the native v, z, y at position zero."""
    def loss(params, tokens, delta, fraction):
        trace = EndpointTrace((delta, None))
        marker = head_output_probe.set(trace)
        try:
            logits = nnx.merge(graph, params)(tokens[:, :-1], deterministic=True)
        finally:
            head_output_probe.reset(marker)
        captured = tuple(jnp.stack(parts) for parts in zip(*trace.rows, strict=True))
        return cross_entropy_loss(logits, tokens[:, 1:]) * fraction, (captured, jnp.stack(trace.normalized))

    gradient = jax.value_and_grad(loss, argnums=(0, 2), has_aux=True)
    degree, layers = model.attention_degree, model.num_layers

    @jax.jit
    def probe(params, tokens, fraction):
        shape = (2, layers, tokens.shape[0], tokens.shape[1] - 1, model.num_heads, model.value_head_dim)
        (nll, (captured, normalized)), (param_grad, (h, g)) = gradient(params, tokens, jnp.zeros(shape), fraction)
        q, k, v, z = captured[:4]
        bias = jax.lax.map(lambda args: stored_bias_contributions(*args, degree), (q, k, v, h))
        flattened = jnp.abs(bias).transpose(0, 3, 4, 1, 2).reshape(layers, model.num_heads, degree + 1, -1)
        geometry = selected_geometry(captured, h, g, bias, bias, monitored, None, None)
        # Keep the historical diagnostic outputs live to preserve its gradient/geometry compilation.
        old_outputs = (nll, bias.sum((1, 2)), param_grad["polynomial_coefficients"][...],
                       jnp.abs(bias).sum((1, 2)), jax.lax.top_k(flattened, 8)[0], geometry)
        native = (v[:, :, 0].astype(jnp.float32), z[:, :, 0].astype(jnp.float32), normalized)
        return old_outputs, native

    return probe


def evaluate(run, parent):
    recipe = yaml.safe_load((run / "config.yaml").read_text())["evaluation"]
    if parent.name != recipe["parent_run_id"] or file_sha256(parent / "config.yaml") != recipe["parent_config_sha256"]:
        raise ValueError("Parent model mismatch")
    attribution_file = parent.parent / recipe["driving_rows_run_id"] / "metrics.jsonl"
    if file_sha256(attribution_file) != recipe["driving_rows_metrics_sha256"]:
        raise ValueError("Original attribution changed")
    if len(jax.devices()) != 1 or "H100" not in jax.devices()[0].device_kind:
        raise ValueError(str(jax.devices()))
    config = load_config(parent / "config.yaml")
    manifest = Path(config.data.train_manifest)
    if file_sha256(manifest) != recipe["train_manifest_sha256"]:
        raise ValueError("Training manifest mismatch")
    validated_manifest = (manifest, json.loads(manifest.read_text()))
    template = create_state(config, jax.random.PRNGKey(config.train.seed))
    direct = first_token_forward(template.graphdef)
    layers = sorted({e["layer"] for e in recipe["events"]})
    with_grad = attribution_probe(template.graphdef, config.model, jnp.asarray(layers))
    micro = recipe["microbatch"]
    with (run / "metrics.jsonl").open("w") as metrics:
        for spec in recipe["events"]:
            update = spec["update"]
            folder = parent / "checkpoints" / "gradient_events" / str(update)
            event = json.loads((folder / "event.json").read_text())
            with ocp.StandardCheckpointer() as chk:
                state = chk.restore(folder / str(update - 1) / "default", target={"state": template})["state"]
            if int(state.step) != update - 1 or state_sha256(state) != spec["pre_update_state_sha256"]:
                raise ValueError(f"State differs at {update}")
            tokens = np.asarray(next(PackedBatchIterator(manifest, batch_size=config.data.batch_size,
                sequence_length=config.data.sequence_length, start_sequence=spec["sequences"]["first"],
                validated_manifest=validated_manifest)))
            train_batch = tokens.reshape(-1, config.train.micro_batch_size, tokens.shape[-1])
            rng = jax.random.fold_in(jax.random.PRNGKey(config.train.seed), update)
            if state_sha256(train_batch) != spec["batch_sha256"] or state_sha256(rng) != spec["rng_sha256"]:
                raise ValueError(f"Batch or RNG mismatch at {update}")
            seq = spec["candidate_sequence"]
            start = seq // micro * micro
            probe_tokens = jnp.asarray(tokens[start:start + micro])
            idx = (spec["layer"], seq - start, spec["head"])
            print(f"update {update}: computing one verified full optimizer step", flush=True)
            updated, loss, numeric, _, coordinates = accumulated_train_step(
                state, jnp.asarray(train_batch), jax.random.split(rng, len(train_batch)),
                check_all_gradients=True, collect_telemetry=True, query_gradient_dynamics=True)
            metrics_row = dict(update=update, sequence=seq, head=spec["head"], layer=spec["layer"],
                               reference_rms=spec["reference_native_rms"], replay_gradient_norm=float(numeric[1]),
                               archived_gradient_norm=event["gradient_norm_pre_clip"], loss=float(loss),
                               coord_comparison=coordinate_agreement(parent, spec, np.asarray(coordinates)),
                               microbatch=micro, optimizer_microbatch=config.train.micro_batch_size)
            vectors = {}
            for kind in ("forward", "attribution"):
                endpoints = []
                for label, params in (("before", state.params), ("after", updated.params)):
                    if kind == "attribution":
                        original, native = jax.device_get(with_grad(params, probe_tokens, micro / len(tokens)))
                        geometry = original[-1]
                        row = (layers.index(spec["layer"]), spec["order"], 0)
                        score = float(geometry["score"][row][0])
                        position = int(geometry["position"][row])
                        weight = None
                        if position == 0 and score:
                            basis = score ** spec["order"] / math.factorial(spec["order"])
                            v = geometry["moment"][row].astype(np.float64) / basis
                            weight = float(np.dot(v, geometry["z"][row]) / np.dot(v, v))
                        metrics_row["winner_" + label] = dict(
                            sequence=start+int(geometry["sequence"][row]), head=int(geometry["head"][row]),
                            position=position, native_weight_from_moment=weight, native_rms=float(np.sqrt(np.mean(
                                np.square(geometry["z"][row].astype(np.float64))))), gradient=float(geometry["bias"][row]))
                    else:
                        native = jax.device_get(direct(params, probe_tokens[:, :-1]))
                    endpoints.append(native)
                    for field, arr in zip(("v", "z", "y"), native, strict=True):
                        vectors[f"{kind}_{label}_{field}"] = arr[idx]
                summary, _ = describe(endpoints[0], endpoints[1], math.sqrt(config.model.rms_norm_eps),
                                      tokens[start:start+micro, 0], idx)
                result = summary["target"]
                result["sequence_in_batch"] = seq
                metrics_row[kind] = result
                print(update, kind, result, flush=True)
            np.savez_compressed(run / f"target_{update:06d}.npz", **vectors)
            metrics.write(json.dumps(metrics_row, sort_keys=True, allow_nan=False) + "\n")
            metrics.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("parent", type=Path)
    args = parser.parse_args()
    evaluate(args.run.resolve(), args.parent.resolve())
