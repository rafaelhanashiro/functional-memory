"""Compare next-token predictions for the same first positions across a recorded static update."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import yaml

from experiments.transformer_pp.evaluate_query_sign_crossing import FirstTokens
from experiments.transformer_pp.evaluate_static_sign_crossings import coordinate_agreement, file_sha256
from scaffolds.records import capture_artifacts
from scaffolds.transformer.attention.multihead import head_output_probe
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.data.packed import PackedBatchIterator
from scaffolds.transformer.training.checkpointing import state_sha256
from scaffolds.transformer.training.loop import accumulated_train_step
from scaffolds.transformer.training.state import create_state


def prediction_capture(graph):
    @jax.jit
    def forward(params, inputs):
        trace = FirstTokens()
        marker = head_output_probe.set(trace)
        try:
            logits = nnx.merge(graph, params)(inputs, deterministic=True)
        finally:
            head_output_probe.reset(marker)
        return logits[:, 0].astype(jnp.float32), jnp.stack(trace.value), jnp.stack(trace.raw)
    return forward


def capture_endpoint(forward, params, batch):
    logits, weights, rms = [], [], []
    for micro in batch:
        pred, v, z = jax.device_get(forward(params, micro[:, :-1]))
        v, z = v.astype(np.float64), z.astype(np.float64)
        value_norm = np.sum(v * v, axis=-1)
        if not np.all(value_norm > 0):
            raise ValueError("Cannot identify a weight from a zero value vector")
        logits.append(pred)
        weights.append(np.sum(v * z, axis=-1) / value_norm)
        rms.append(np.sqrt(np.mean(z * z, axis=-1)))
    return np.concatenate(logits), np.concatenate(weights, axis=1), np.concatenate(rms, axis=1)


def flip_masks(w0, w1, r0, r1, threshold):
    flips = w0 * w1 < 0
    return flips, flips & (r0 >= threshold) & (r1 >= threshold)


def measure(run, parent):
    recipe = yaml.safe_load((run / "config.yaml").read_text())["evaluation"]
    step = recipe["ordinary"]
    if (parent.name != recipe["parent_run_id"]
            or file_sha256(parent / "config.yaml") != recipe["parent_config_sha256"]):
        raise ValueError("Parent training configuration mismatch")
    config = load_config(parent / "config.yaml")
    if (len(jax.devices()) != 1 or "H100" not in jax.devices()[0].device_kind
            or config.model.attention_coefficient_conditioning != "static"
            or recipe["position"] != 0 or config.model.rms_norm_eps != recipe["epsilon"]):
        raise ValueError("Unsupported diagnostic recipe or device")
    checkpoint = parent / step["checkpoint_relative_path"]
    tree_hash = capture_artifacts(parent, checkpoint_directory=checkpoint)["selected_checkpoint"]["sha256"]
    if tree_hash != step["checkpoint_tree_sha256"]:
        raise ValueError("Checkpoint does not match the recorded optimizer state")
    template = create_state(config, jax.random.PRNGKey(config.train.seed))
    with ocp.StandardCheckpointer() as checkpointer:
        state = checkpointer.restore(checkpoint / "default", target={"state": template})["state"]
    if int(state.step) != step["pre_update_step"]:
        raise ValueError("Checkpoint restored the wrong step")
    manifest = Path(config.data.train_manifest)
    if file_sha256(manifest) != recipe["train_manifest_sha256"]:
        raise ValueError("Dataset manifest does not match the original training stream")
    tokens = np.asarray(next(PackedBatchIterator(
        manifest, batch_size=config.data.batch_size, sequence_length=config.data.sequence_length,
        start_sequence=step["sequences"]["first"], validated_manifest=(manifest, json.loads(manifest.read_text())),
    )))
    batch = tokens.reshape(-1, config.train.micro_batch_size, tokens.shape[-1])
    rng = jax.random.fold_in(jax.random.PRNGKey(config.train.seed), step["update"])
    if state_sha256(batch) != step["batch_sha256"] or state_sha256(rng) != step["rng_sha256"]:
        raise ValueError("Training inputs differ from the signed-row replay")
    archive = parent.parent / recipe["sign_run_id"] / recipe["sign_file"]
    if file_sha256(archive) != recipe["sign_archive_sha256"]:
        raise ValueError("Signed-row source changed")
    threshold = math.sqrt(recipe["epsilon"]) * recipe["saturation_floor_multiple"]
    with np.load(archive) as a:
        if not np.array_equal(tokens[:, 0], a["first_token_id"]):
            raise ValueError("First tokens differ from the signed-row replay")
        old_flip, old_sat = flip_masks(a["weight_before"], a["weight_after"], a["rms_before"], a["rms_after"], threshold)

    forward = prediction_capture(template.graphdef)
    inputs = jnp.asarray(batch)
    print("Capturing pre-update predictions and signs", flush=True)
    logits0, w0, r0 = capture_endpoint(forward, state.params, inputs)
    updated, loss, numerical, _, coords = accumulated_train_step(
        state, inputs, jax.random.split(rng, len(batch)), check_all_gradients=True,
        collect_telemetry=True, query_gradient_dynamics=True,
    )
    replay_norm = float(numerical[1])
    agreement = coordinate_agreement(parent, step, np.asarray(coords))
    print(f"Replayed pre-clip norm {replay_norm}; capturing post-update predictions", flush=True)
    logits1, w1, r1 = capture_endpoint(forward, updated.params, inputs)
    flips, saturated = flip_masks(w0, w1, r0, r1, threshold)
    log0, log1 = [x.astype(np.float64) for x in (logits0, logits1)]
    for logprob in (log0, log1):
        logprob -= logprob.max(axis=1, keepdims=True)
        logprob -= np.log(np.exp(logprob).sum(axis=1, keepdims=True))
    kl = np.sum(np.exp(log0) * (log0 - log1), axis=1)
    seq = np.arange(len(tokens))
    nll0, nll1 = -log0[seq, tokens[:, 1]], -log1[seq, tokens[:, 1]]
    if not np.all(np.isfinite(kl)) or kl.min() < -1e-12:
        raise ValueError("Invalid prediction KL")
    arrays = dict(sequence=seq, first_token_id=tokens[:, 0], target_id=tokens[:, 1],
                  archived_saturated_flips=old_sat.sum((0, 2)), replay_saturated_flips=saturated.sum((0, 2)),
                  archived_flips=old_flip.sum((0, 2)), replay_flips=flips.sum((0, 2)), kl_pre_post=kl,
                  nll_before=nll0, nll_after=nll1, nll_change=nll1 - nll0,
                  top1_before=log0.argmax(axis=1), top1_after=log1.argmax(axis=1))
    with (run / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(arrays)
        writer.writerows(zip(*arrays.values(), strict=True))
    summary = dict(update=step["update"], sequences=len(seq), saturated_flip_rows=int(saturated.sum()),
                   archived_saturated_mask_disagreements=int((old_sat != saturated).sum()),
                   archived_sign_crossing_mask_disagreements=int((old_flip != flips).sum()),
                   mean_kl=float(kl.mean()), median_kl=float(np.median(kl)), maximum_kl=float(kl.max()),
                   mean_nll_change=float((nll1 - nll0).mean()), top1_changes=int((log0.argmax(1) != log1.argmax(1)).sum()),
                   loss=float(loss), grad_norm_pre_clip=replay_norm, archived_norm=step["gradient_norm_pre_clip"],
                   coefficient_update_agreement=agreement)
    np.savez_compressed(run / "predictions.npz", logits_before=logits0, logits_after=logits1,
                        weight_before=w0, weight_after=w1, rms_before=r0, rms_after=r1, **arrays)
    (run / "metrics.jsonl").write_text(json.dumps(summary, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("parent", type=Path)
    args = parser.parse_args()
    measure(args.run.resolve(), args.parent.resolve())
