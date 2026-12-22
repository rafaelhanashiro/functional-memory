"""Measure the validation impact of one head output's path into the backbone gradient."""
import hashlib
import json
import math

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from experiments.transformer_pp.query_spike_replay import restore, validate
from scaffolds.transformer.attention.multihead import head_output_probe
from scaffolds.transformer.training.loop import microbatch_loss_and_grads
from scaffolds.transformer.training.optim import split_coefficient_params


class _Stop:
    """Stop backpropagation at one pre-normalization vector without changing its value."""
    def __init__(self, coordinate, micro):
        self.coordinate = coordinate
        self.micro = micro
        self.layer = 0

    def before_norm(self, q, k, v, z, operands, gain, x):
        layer, sequence, position, head = self.coordinate
        b, t, h = z.shape[:3]
        mask = ((layer == self.layer)
                & (sequence == self.micro * b + jnp.arange(b)[:, None, None])
                & (position == jnp.arange(t)[None, :, None])
                & (head == jnp.arange(h)[None, None, :]))
        self.layer += 1
        return jnp.where(mask[..., None], jax.lax.stop_gradient(z), z)

    def after_norm(self, y):
        return y


@nnx.jit
def recompute(before, after, history, batches, rngs, coordinate):
    c0, backbone = split_coefficient_params(before.params)
    coeffs, _ = split_coefficient_params(after.params)
    # All four snapshots are from the real update. Changing a gradient here
    # cannot affect the coefficients used on the next minibatch.
    snapshots = jax.tree.map(lambda c, h: jnp.concatenate([c[None], h[:-1]]), c0, history)
    zero = jax.tree.map(jnp.zeros_like, backbone)
    count = before.tx.substeps

    def group(total, inputs):
        current, group_batches, group_rngs, indices = inputs
        state = before.replace(params=nnx.merge_state(current, backbone))

        def micro(acc, data):
            batch, rng, index = data
            ctx = head_output_probe.set(_Stop(coordinate, index))
            try:
                loss, grads = microbatch_loss_and_grads(state, batch, rng)
            finally:
                head_output_probe.reset(ctx)
            _, db = split_coefficient_params(grads)
            return jax.tree.map(jnp.add, acc, db), loss

        db, losses = jax.lax.scan(micro, zero, (group_batches, group_rngs, indices))
        db = jax.tree.map(lambda x: x / len(indices), db)
        return jax.tree.map(jnp.add, total, db), (optax.tree.norm(db), losses.mean())

    grouped = tuple(x.reshape(count, len(x)//count, *x.shape[1:]) for x in (batches, rngs, jnp.arange(len(batches))))
    total, (norms, losses) = jax.lax.scan(group, zero, (snapshots, *grouped))
    mean = jax.tree.map(lambda x: x / count, total)
    delta, opt = before.tx.backbone.update(mean, before.opt_state.backbone, backbone)
    result = after.replace(params=nnx.merge_state(coeffs, optax.apply_updates(backbone, delta)),
                           opt_state=after.opt_state._replace(backbone=opt))
    return result, norms, losses, optax.tree.norm(mean)


def run_diagnostic(parent, recipe, source, emit):
    raw = (source / "metrics.jsonl").read_bytes()
    if source.name != recipe["localization_run_id"] or hashlib.sha256(raw).hexdigest() != recipe["localization_metrics_sha256"]:
        raise ValueError("Unexpected localization results")
    rows = [json.loads(line) for line in raw.splitlines()]
    for target in recipe["targets"]:
        step, sub = target["update"], target["substep"] - 1
        loc = next(x for x in rows if x["event"] == "localization" and x["update"] == step)
        row = loc["actual"]["rows"][0]
        if row["coordinate"] != target["coordinate"] or loc["substep"] != sub + 1:
            raise ValueError("Selected output differs from localization")
        config, before, after, _, batches, rngs, history, summary = restore(parent, recipe, step)
        coord = target["coordinate"].copy()
        coord[1] += sub * recipe["sequences_per_substep"]
        results = {}
        for label, indices in (("control", [-1]*4), ("without_row", coord)):
            model, norms, losses, norm = recompute(before, after, history, batches, rngs, jnp.asarray(indices, jnp.int32))
            reference = summary["actual"]["backbone_gradient_norm"].copy()
            if label == "without_row":
                reference[sub] = row["backbone_norm_without_row"]
            print(step, label, "backbone gradient norms", norms, "average gradient norm", float(norm), flush=True)
            np.testing.assert_allclose(norms, reference, rtol=0.005)
            np.testing.assert_allclose(losses, summary["actual"]["nll"], rtol=1e-5)
            results[label] = dict(substep_norms=norms.tolist(), train_nll=losses.tolist(),
                                  averaged_backbone_gradient_norm=float(norm), validation_loss=validate(model, config))
        np.testing.assert_allclose(results["control"]["train_nll"], results["without_row"]["train_nll"], atol=1.e-6)
        full = next(x["factorial_nll"] for x in rows if x["event"] == "attribution" and x["update"] == step)
        if not math.isclose(results["control"]["validation_loss"], full["full"], abs_tol=0.001):
            raise ValueError("Unmasked backbone update does not reproduce the original validation loss")
        emit(dict(event="head_removal", target=target, before_nll=full["before"], full_nll=full["full"],
                  replay=summary["replay"], **results))
        print(step, "validation before / full / control / masked", full["before"], full["full"],
              results["control"]["validation_loss"], results["without_row"]["validation_loss"], flush=True)
