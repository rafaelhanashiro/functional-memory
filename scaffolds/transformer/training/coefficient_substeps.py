"""Several coefficient updates at a fixed backbone, then one backbone update."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from scaffolds.transformer.training import telemetry
from scaffolds.transformer.training.coefficient_release import schedule_count
from scaffolds.transformer.training.optim import split_coefficient_params


def substep_train_step(state, batches, rngs, *, loss_and_grads, check_all_gradients,
                       collect_telemetry, coefficient_penalty, query_gradient_dynamics):
    """Trace inside the one-device train step. Never stack K copies of the backbone."""
    if coefficient_penalty or query_gradient_dynamics:
        raise ValueError("Coefficient substeps cannot use a coefficient penalty or query gradient dynamics")
    tx = state.tx
    count = tx.substeps
    coefficients, backbone = split_coefficient_params(state.params)
    reductions = {} if collect_telemetry else None
    zeros = jax.tree.map(jnp.zeros_like, state.params)

    def group(x):
        if tx.batch_mode == "repeat":
            # Replay exactly the same data and random draws on every pass.
            return jnp.broadcast_to(x, (count, *x.shape))
        if x.shape[0] % count:
            raise ValueError("Split coefficient substeps need evenly divisible microbatches")
        return x.reshape((count, x.shape[0] // count, *x.shape[1:]))

    def substep(carry, inputs):
        coeffs, opt_state, total_grads = carry
        current = state.replace(params=nnx.merge_state(coeffs, backbone))

        def accumulate(sums, micro):
            loss, grads, *stats = loss_and_grads(current, *micro, telemetry_reductions=reductions)
            return (sums[0] + loss, jax.tree.map(jnp.add, sums[1], grads)), stats[0] if collect_telemetry else None

        (loss, grads), stats = jax.lax.scan(accumulate, (jnp.float32(0), zeros), inputs)
        scale = 1.0 / inputs[0].shape[0]
        grads = jax.tree.map(lambda x: x * scale, grads)
        dc, db = split_coefficient_params(grads)
        updates, opt_state = tx.coefficients.update(dc, opt_state, coeffs)
        coeffs = optax.apply_updates(coeffs, updates)
        measurements = dict(nll=loss * scale, coefficient_gradient_norm=optax.tree.norm(dc),
                            backbone_gradient_norm=optax.tree.norm(db), coefficient_update_norm=optax.tree.norm(updates),
                            coefficient_norm=optax.tree.norm(coeffs))
        return (coeffs, opt_state, jax.tree.map(jnp.add, total_grads, grads)), (measurements, coeffs, stats)

    initial = (coefficients, state.opt_state.coefficients, zeros)
    (coefficients, coeff_state, summed), (metrics, history, stats) = jax.lax.scan(
        substep, initial, (group(batches), group(rngs)))
    # Average *before* clipping the backbone. The mean coefficient gradient is
    # used only for the existing window telemetry, never to change parameters.
    grads = jax.tree.map(lambda x: x / count, summed)
    _, db = split_coefficient_params(grads)
    updates, backbone_state = tx.backbone.update(db, state.opt_state.backbone, backbone)
    params = nnx.merge_state(coefficients, optax.apply_updates(backbone, updates))
    updated = state.replace(step=state.step + 1, params=params,
                            opt_state=state.opt_state._replace(coefficients=coeff_state, backbone=backbone_state))
    loss = metrics["nll"].mean()
    metrics["averaged_backbone_gradient_norm"] = optax.tree.norm(db)
    # A value above the threshold means that at least one of the K+1 updates clipped.
    norm = jnp.maximum(metrics["averaged_backbone_gradient_norm"], metrics["coefficient_gradient_norm"].max())
    numerical = jnp.stack((loss, norm, optax.tree.norm(params)))
    finite = jnp.isfinite(numerical).all() & jnp.isfinite(jnp.concatenate(
        [jnp.atleast_1d(x) for x in metrics.values()])).all()
    outputs = (updated, jnp.where(finite, loss, jnp.nan))
    if check_all_gradients:
        outputs += (numerical,)
    if collect_telemetry:
        stacked = jax.tree.map(lambda x: x.reshape((-1, *x.shape[2:])), stats)
        outputs += (telemetry.single_device_statistics(stacked, reductions, state.params, grads, params),)
    return (*outputs, metrics, history)


def probe_losses(before, history, train_batch, heldout_batch, evaluate_batch):
    """Compare coefficient snapshots 0..K on identical inputs at the original backbone."""
    _, backbone = split_coefficient_params(before.params)
    losses = {"train_nll": [], "heldout_nll": []}
    for index in range(before.tx.substeps + 1):
        snapshot = before
        if index:
            coeffs = jax.tree.map(lambda x: x[index - 1], history)
            snapshot = before.replace(params=nnx.merge_state(coeffs, backbone))
        losses["train_nll"].append(evaluate_batch(snapshot, train_batch))
        losses["heldout_nll"].append(evaluate_batch(snapshot, heldout_batch))
    return losses


def window_record(state, step, window, probe, clip_norm):
    """Window means and maxima by substep, plus the last update's controlled probe."""
    tx = state.tx
    coefficients = int(schedule_count(state.opt_state.coefficients))
    backbone = int(schedule_count(state.opt_state.backbone))
    if (coefficients, backbone) != (step * tx.substeps, step):
        raise RuntimeError(f"Unexpected optimizer clocks at update {step}: {coefficients}, {backbone}")
    values = {key: np.stack([row[key] for row in window]) for key in window[0]}
    return {
        "mode": tx.batch_mode, "count": tx.substeps, "coefficient_updates": coefficients,
        "backbone_updates": backbone, "window_updates": len(window),
        "mean": {key: val.mean(axis=0, dtype=np.float64).tolist() for key, val in values.items()},
        "max": {key: val.max(axis=0).tolist() for key, val in values.items()},
        "coefficient_clipped_fraction": (values["coefficient_gradient_norm"] > clip_norm).mean(axis=0).tolist(),
        "backbone_clipped_fraction": float((values["averaged_backbone_gradient_norm"] > clip_norm).mean()),
        "probe": probe,
    }
