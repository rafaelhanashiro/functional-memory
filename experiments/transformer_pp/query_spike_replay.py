"""Attribute two archived gradient spikes and change one backbone gradient in a paired replay."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml
from flax import nnx

from experiments.transformer_pp.query_spike_inputs import load_inputs, eval_manifest, training_batches
from scaffolds.transformer.data.loaders import make_eval_iterator
from scaffolds.transformer.training.checkpointing import state_sha256
from scaffolds.transformer.training.loop import accumulated_train_step, evaluate, microbatch_loss_and_grads
from scaffolds.transformer.training.optim import split_coefficient_params


def split_step(state, batches, rngs):
    # Use the original production program including telemetry, even in the control branch.
    return accumulated_train_step(state, batches, rngs, check_all_gradients=True, collect_telemetry=True)


@nnx.jit
def fixed_backbone_gradient(state, batches, rngs):
    """Recompute all four backbone gradients with the initial generator parameters.

    The aggregation order and clipping match the original. No coefficient optimizer runs here.
    """
    _, backbone = split_coefficient_params(state.params)
    zero = jax.tree.map(jnp.zeros_like, backbone)
    count = state.tx.substeps

    def group(total, inputs):
        def micro(acc, pair):
            _, grads = microbatch_loss_and_grads(state, *pair)
            _, db = split_coefficient_params(grads)
            return jax.tree.map(jnp.add, acc, db), None

        gradient, _ = jax.lax.scan(micro, zero, inputs)
        gradient = jax.tree.map(lambda x: x / len(inputs[0]), gradient)
        return jax.tree.map(jnp.add, total, gradient), optax.tree.norm(gradient)

    grouped = tuple(x.reshape(count, len(x) // count, *x.shape[1:]) for x in (batches, rngs))
    total, norms = jax.lax.scan(group, zero, grouped)
    mean = jax.tree.map(lambda x: x / count, total)
    delta, opt_state = state.tx.backbone.update(mean, state.opt_state.backbone, backbone)
    return optax.apply_updates(backbone, delta), opt_state, norms, optax.tree.norm(mean)


def intervention(before, after, batches, rngs):
    """Retain the four actual coefficient updates and their complete Adam state."""
    new_backbone, opt_state, norms, norm = fixed_backbone_gradient(before, batches, rngs)
    coeffs, _ = split_coefficient_params(after.params)
    result = after.replace(params=nnx.merge_state(coeffs, new_backbone),
                           opt_state=after.opt_state._replace(backbone=opt_state))
    return result, dict(backbone_gradient_norm=np.asarray(norms).tolist(),
                        averaged_backbone_gradient_norm=float(norm))


def factorial_states(before, after, alternative):
    c0, b0 = split_coefficient_params(before.params)
    c4, b1 = split_coefficient_params(after.params)
    return dict(before=before, coefficients_only=before.replace(params=nnx.merge_state(c4, b0)),
                backbone_only=before.replace(params=nnx.merge_state(c0, b1)), full=after,
                alternative_backbone_with_actual_coefficients=alternative)



def validate(state, config):
    # The same 19 batches, batching and seeds as production validation.
    result = evaluate(state, make_eval_iterator(config.data, validated_manifest=eval_manifest(config)),
                      config.train.eval_batches, eval_seed=config.train.seed,
                      micro_batch_size=config.train.micro_batch_size)
    if not math.isfinite(result):
        raise ValueError("Nonfinite validation loss")
    return result


def restore(parent, recipe, update):
    print(f"Verifying state, data and RNG for update {update}", flush=True)
    spec = next(event for event in recipe["events"] if event["update"] == update)
    config, before, batches, rngs, evidence = load_inputs(parent, update)
    if (config.optim.coefficient_batch_mode != "split" or config.optim.coefficient_substeps != 4
            or config.train.micro_batch_size != recipe["micro_batch_size"]
            or config.train.eval_batches != recipe["eval_batches"] or config.data.batch_size != recipe["eval_batch_size"]
            or evidence["source_commit"] != recipe["parent_training_source"]
            or evidence["config_sha256"] != recipe["parent_config_sha256"] or parent.name != recipe["parent_run_id"]
            or any(evidence[key] != spec[key] for key in ("batch_sha256", "rng_sha256", "pre_update_state_sha256"))
            or any(evidence["data_identity"][key] != recipe[key] for key in ("train_manifest_sha256", "eval_manifest_sha256"))):
        raise ValueError("Source inputs differ from the diagnostic selection")
    after, loss, numerical, _, measurements, history = split_step(before, batches, rngs)
    logged = dict(loss=float(loss), gradient_norm_pre_clip=float(numerical[1]),
                  updated_parameter_norm=float(numerical[2]))
    print(f"Update {update} replay {logged}, archived gradient {evidence['gradient_norm_pre_clip']}", flush=True)
    # Report discrepancies explicitly. A replay on which the spike vanished cannot explain that event.
    if any(not math.isclose(value, evidence[key], rel_tol=0.005 if key == "gradient_norm_pre_clip" else 1e-5)
           for key, value in logged.items()):
        raise ValueError("Replay differs from the archived update")
    alt, fixed = intervention(before, after, batches, rngs)
    actual = {key: np.asarray(value).tolist() for key, value in measurements.items()}
    print(f"Backbone norms by substep: actual {actual['backbone_gradient_norm']}, fixed {fixed}", flush=True)
    return (config, before, after, alt, batches, rngs, history,
            dict(update=update, evidence=evidence, replay=logged, actual=actual, fixed=fixed))


def attribute(parent, recipe, update, emit):
    from experiments.transformer_pp.query_spike_localization import localize

    config, before, after, alt, batches, rngs, history, summary = restore(parent, recipe, update)
    losses = {}
    for name, state in factorial_states(before, after, alt).items():
        losses[name] = validate(state, config)
        print(f"Update {update} validation {name} {losses[name]:.9f}", flush=True)
    summary["factorial_nll"] = losses
    summary["interaction_nll"] = losses["full"] - losses["coefficients_only"] - losses["backbone_only"] + losses["before"]
    emit(dict(event="attribution", **summary))
    index = int(np.argmax(summary["actual"]["backbone_gradient_norm"]))
    width = len(batches) // before.tx.substeps
    start = index * width
    args = (batches[start:start + width], rngs[start:start + width], config)
    current = before
    if index:
        _, backbone = split_coefficient_params(before.params)
        coeff = jax.tree.map(lambda x: x[index - 1], history)
        current = before.replace(params=nnx.merge_state(coeff, backbone))
    traced = localize(current, *args)
    row = dict(event="localization", update=update, substep=index + 1,
               sequence_offset=start * batches.shape[1], actual=traced)
    emit(row)
    if index:
        target = tuple(traced["rows"][0]["coordinate"])
        emit(dict(event="localization_fixed", update=update, substep=index + 1,
                  sequence_offset=row["sequence_offset"], target=target, fixed=localize(before, *args, target=target)))


def continue_pair(parent, recipe, emit):
    start = recipe["intervention_step"]
    config, _, original, changed, _, _, _, summary = restore(parent, recipe, start)
    emit(dict(event="intervention", **summary))
    source = (parent / "metrics.jsonl").read_bytes()
    if hashlib.sha256(source).hexdigest() != recipe["parent_metrics_sha256"]:
        raise ValueError("Changed parent measurements")
    parent_scores = {item["step"]: item["validation_nll"] for item in map(json.loads, source.splitlines())}
    check = next(x for x in recipe["events"] if x["update"] == recipe["verify_against_pre_update"])
    reproduced = False
    last_pair = max(recipe["paired_steps"])
    for step in range(start, max(recipe["comparison_steps"]) + 1):
        if step > start:
            # Both branches consume the same packed batch and RNG. The intervention is never repeated.
            batch = training_batches(config, step)
            rngs = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(config.train.seed), step), len(batch))
            changed, loss, numbers, *_ = split_step(changed, batch, rngs)
            stats = dict(changed_loss=float(loss), changed_norm=float(numbers[1]))
            if original is not None:
                original, loss, numbers, *_ = split_step(original, batch, rngs)
                stats.update(original_loss=float(loss), original_norm=float(numbers[1]))
            emit(dict(event="training", update=step, **stats))
        if step == check["pre_update_step"]:
            digest = state_sha256(original)
            reproduced = digest == check["pre_update_state_sha256"]
            emit(dict(event="state_check", update=step, replay_sha256=digest, exact=reproduced))
            print(f"Pre-603 original state matches archived SHA256: {reproduced}", flush=True)
        if step in recipe["paired_steps"] or step in recipe["comparison_steps"]:
            baseline = validate(original, config) if original is not None else parent_scores[step]
            alternative = validate(changed, config)
            emit(dict(event="paired_validation", update=step, original_nll=baseline, changed_nll=alternative,
                      original_source="parent" if original is None else "replay",
                      archived_nll=parent_scores.get(step), delta_nll=alternative - baseline))
            print(f"Step {step} original {baseline:.9f}, changed {alternative:.9f}, "
                  f"delta {alternative-baseline:+.9f}", flush=True)
        if step == last_pair and reproduced:
            original = None
        if step % 25 == 0:
            print(f"Continued through step {step}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--localization", type=Path)
    args = parser.parse_args()
    run, parent = args.run.resolve(), args.parent.resolve()
    recipe = yaml.safe_load((run / "config.yaml").read_text())["evaluation"]
    if len(jax.devices()) != 1 or "B300" not in jax.devices()[0].device_kind:
        raise ValueError("Replay needs one B300 matching the training device")
    with (run / "metrics.jsonl").open("w") as stream:
        def emit(row):
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()

        if recipe["mode"] == "head_removal":
            from experiments.transformer_pp.query_spike_head_removal import run_diagnostic
            run_diagnostic(parent, recipe, args.localization, emit)
        elif recipe["mode"] == "trajectory":
            continue_pair(parent, recipe, emit)
        elif recipe["mode"] == "replay":
            for update in recipe["updates"]:
                attribute(parent, recipe, update, emit)
        else:
            raise ValueError(recipe["mode"])


if __name__ == "__main__":
    main()
