"""Localize a split-query gradient on a frozen, pre-substep parameter snapshot.

Keep the configured attention kernel for the forward and VJP. Perturbations at
the head output and coefficient readout expose their cotangents. Stopping one
head row in the backward pass tests its effect on the *whole* backbone norm.
"""
from functools import partial
import math

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from scaffolds.transformer.attention.input_dependent import readout_probe
from scaffolds.transformer.attention.multihead import head_output_probe
from scaffolds.transformer.training.loop import cross_entropy_loss
from scaffolds.transformer.training.optim import split_coefficient_params
from scaffolds.transformer.training.randomness import model_forward_rngs


class _Trace:
    def __init__(self, delta, micro, stop):
        self.dz, self.dc = delta
        self.micro, self.stop = micro, stop
        self.rows = []

    def readout(self, coefficients, gate):
        return coefficients + self.dc[len(self.rows)]

    def before_norm(self, q, k, v, z, operands, gain, x):
        layer = len(self.rows)
        self.rows.append((q, k, v, z, operands["query_polynomial_coefficients"]))
        b, t, h = z.shape[:3]
        mask = ((self.stop[0] == layer)
                & (self.stop[1] == self.micro*b + jnp.arange(b)[:, None, None])
                & (self.stop[2] == jnp.arange(t)[None, :, None])
                & (self.stop[3] == jnp.arange(h)[None, None, :]))
        return jnp.where(mask[..., None], jax.lax.stop_gradient(z), z) + self.dz[layer].astype(z.dtype)

    def after_norm(self, y):
        return y


def _norms(grads):
    coeff, backbone = split_coefficient_params(grads)
    return dict(coefficient_norm=optax.tree.norm(coeff), backbone_norm=optax.tree.norm(backbone))


@partial(jax.jit, static_argnames=("dims",))
def _measure(graph, params, batches, rngs, stop, target, dims):
    layers, heads, width, degree = dims
    count, b, length = batches.shape
    shape = (layers, b, length-1, heads)
    delta = (jnp.zeros((*shape, width)), jnp.zeros((*shape, degree+1)))
    factorials = jnp.asarray([math.factorial(r) for r in range(degree+1)], jnp.float32)

    def forward(weights, perturbation, micro, batch, rng):
        trace = _Trace(perturbation, micro, stop)
        ctx = head_output_probe.set(trace)
        read = readout_probe.set(trace.readout)
        try:
            logits = nnx.merge(graph, weights)(batch[:, :-1], deterministic=False, rngs=model_forward_rngs(rng))
        finally:
            head_output_probe.reset(ctx)
            readout_probe.reset(read)
        assert len(trace.rows) == layers
        return cross_entropy_loss(logits, batch[:, 1:]), tuple(jnp.stack(x) for x in zip(*trace.rows, strict=True))

    differentiate = jax.value_and_grad(forward, argnums=(0, 1), has_aux=True)

    def step(total, inputs):
        (loss, (q, k, v, z, c)), (grads, (dz, dc)) = differentiate(params, delta, *inputs)
        # Scale after the VJP, as in training. Bias is stored before factorial scaling.
        dz, db = dz / count, dc / count / factorials
        bias_sq, dz_sq = (jnp.sum(x*x, axis=-1) for x in (db, dz))

        def winner(criterion):
            return jnp.stack(jnp.unravel_index(jnp.argmax(criterion), shape))

        indices = jnp.stack((winner(bias_sq), winner(dz_sq),
                             winner(jnp.where(jnp.arange(length-1)[None, None, :, None] > 0, bias_sq, -1.)),
                             target.at[1].set(target[1] % b)))
        layer, sequence, position, head = indices.T
        idx = (layer, sequence, position, head)
        keys, values = (x.transpose(0, 1, 3, 2, 4)[layer, sequence, head] for x in (k, v))
        rows = dict(coordinate=indices, q=q[idx], k=keys, v=values, z=z[idx], c=c[idx], dz=dz[idx], db=db[idx])
        return jax.tree.map(jnp.add, total, grads), (dict(nll=loss, **_norms(grads)), rows)

    total, (micro, rows) = jax.lax.scan(step, jax.tree.map(jnp.zeros_like, params),
                                      (jnp.arange(count), batches, rngs))
    return _norms(jax.tree.map(lambda x: x / count, total)), micro, rows


def _describe(row, coordinate, eps):
    """Use native z, db and dz. Reconstruct per-key scores and weights in high precision."""
    visible = coordinate[2]+1
    query, keys, values, z, c, dz, db = (np.asarray(row[k], np.float64) for k in ("q", "k", "v", "z", "c", "dz", "db"))
    scores = (keys[:visible] @ query) / math.sqrt(query.size)
    order = int(np.argmax(abs(db)))
    dw = values[:visible] @ dz
    key = int(np.argmax(abs(dw * scores**order)))
    terms = c * scores[key]**np.arange(c.size)
    rms = float(np.sqrt(np.mean(z*z)))
    v = values[0]
    return dict(coordinate=coordinate, visible_keys=visible, key=key, score=float(scores[key]),
                reconstructed_weight=float(terms.sum()), polynomial_terms=terms.tolist(),
                native_weight=float(z @ v / (v @ v)) if visible == 1 and v @ v > 0 else None,
                z_rms=rms, rms_floor=math.sqrt(eps), below_floor=rms < math.sqrt(eps),
                dz_norm=float(np.linalg.norm(dz)), bias_norm=float(np.linalg.norm(db)),
                dominant_order=order, d_bias=db.tolist(), d_weight=float(dw[key]))


def localize(state, batches, rngs, config, target=None):
    """Probe one substep. Coordinates are zero-based (layer, sequence within substep, position, head).

    Row 0 maximizes the norm of the gradient contribution to its head's stored
    bias vector. Include the largest pre-RMS cotangent, the strongest noninitial
    bias contributor and an optional specified row, combining duplicates.
    """
    model = config.model
    if (model.attention_coefficient_conditioning != "query" or model.attention_coefficient_scale != "factorial"
            or model.attention_coefficient_readout != "diagonal" or model.attention_coefficient_parameterization != "direct"
            or model.attention_score_prefactor != "none" or model.attention_score_transform != "identity"):
        raise ValueError("Expected the direct query polynomial with factorial bias scaling")
    dims = (model.num_layers, model.num_heads, model.value_head_dim, model.attention_degree)
    count, b, length = batches.shape
    bounds = (model.num_layers, count*b, length-1, model.num_heads)
    if target is not None and (len(target) != 4 or any(not 0 <= i < n for i, n in zip(target, bounds))):
        raise ValueError(f"Target {target} outside {bounds}")
    requested = jnp.zeros(4, jnp.int32) if target is None else jnp.asarray(target, jnp.int32)

    def measure(stop):
        return _measure(state.graphdef, state.params, batches, rngs, jnp.asarray(stop, jnp.int32), requested, dims)

    norms, micro, rows = jax.device_get(measure([-1]*4))
    report = {k: float(v) for k, v in norms.items()}
    report.update(nll=float(micro["nll"].mean()), microbatches={k: v.tolist() for k, v in micro.items()}, rows=[])
    winners = [("max_bias", 0, "db"), ("max_dz", 1, "dz"), ("max_noninitial_bias", 2, "db")]
    if target is not None:
        winners.append(("target", 3, None))
    selected = {}
    for name, column, metric in winners:
        m = target[1] // b if metric is None else int(np.linalg.norm(rows[metric][:, column], axis=-1).argmax())
        row = {k: v[m, column] for k, v in rows.items()}
        coordinate = row["coordinate"].tolist()
        coordinate[1] += int(m*b)
        if tuple(coordinate) not in selected:
            detail = _describe(row, coordinate, model.rms_norm_eps)
            detail["criteria"] = []
            masked, masked_micro, _ = measure(coordinate)
            detail.update({k+"_without_row": float(v) for k, v in masked.items()})
            detail["nll_without_row"] = float(masked_micro["nll"].mean())
            selected[tuple(coordinate)] = detail
            report["rows"].append(detail)
        selected[tuple(coordinate)]["criteria"].append(name)
    return report
