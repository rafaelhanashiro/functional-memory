"""Trace native attention and head RMSNorm, then decompose coefficient gradients by query and key."""
from __future__ import annotations

import math

from flax import nnx
import jax
import jax.numpy as jnp

from scaffolds.transformer.attention import score_transform
from scaffolds.transformer.attention.nonnegative_polynomial import (
    half_taylor_factor, query_polynomial_from_readout, query_square_reference, split_factors,
)
from scaffolds.transformer.attention.input_dependent import readout_probe
from scaffolds.transformer.attention.multihead import head_output_probe

PRECISION = jax.lax.Precision.HIGHEST


def score_moments(q, k, v, h, model):
    """One layer [batch,time,head,channel]. Return dL/dc_r = h·M_r for every query in causal strips."""
    q, k, v, h = (x.astype(jnp.float32).swapaxes(1, 2) for x in (q, k, v, h))
    time = q.shape[2]
    strip = math.gcd(time, 32)
    def rows(start):
        query = jax.lax.dynamic_slice_in_dim(q, start, strip, axis=2)
        grad = jax.lax.dynamic_slice_in_dim(h, start, strip, axis=2)
        score = jnp.einsum("bhqd,bhkd->bhqk", query, k, precision=PRECISION) / math.sqrt(q.shape[-1])
        hv = jnp.einsum("bhqd,bhkd->bhqk", grad, v, precision=PRECISION)
        mask = jnp.arange(time)[None, :] <= (start + jnp.arange(strip))[:, None]
        score = jnp.where(mask, score, 0.)
        term = jnp.where(mask, hv, 0.)
        factor = score_transform.prefactor(score, model.attention_score_prefactor)
        if factor is not None:
            term = term * factor
        score = score_transform.apply(score, model.attention_score_transform)
        moments = [term.sum(axis=-1)]
        for _ in range(model.attention_degree):
            term = term * score
            moments.append(term.sum(axis=-1))
        return jnp.stack(moments, axis=-1)
    pieces = jax.lax.map(rows, jnp.arange(0, time, strip))
    return pieces.transpose(1, 0, 3, 2, 4).reshape(q.shape[0], time, q.shape[1], model.attention_degree+1)


def evaluate_polynomial(coefficients, score):
    """Horner evaluation with arbitrary common leading shapes."""
    result = jnp.zeros_like(score)
    for r in reversed(range(coefficients.shape[-1])):
        result = result * score + coefficients[..., r]
    return result


def component_coefficients(readout, model):
    """Actual signed summands for additive attention, or factors before squaring."""
    degree, kind = model.attention_degree, model.attention_coefficient_parameterization
    if kind == "direct":
        return (readout,)
    if kind == "sum_of_two":
        scale = jnp.asarray([2 * math.factorial(i) for i in range(degree + 1)], jnp.float32)
        return tuple(part / scale for part in jnp.split(readout, 2, axis=-1))
    if kind == "single_square":
        return (jnp.asarray(half_taylor_factor(degree)) * (1. + readout) / 2.,)
    fixed = jnp.asarray(query_square_reference(degree, model.attention_coefficient_initialization))
    return split_factors(fixed * (1. + readout) / 2., degree)


def first_token_measurements(capture, h, bias, generated, expand, scale, gates, amplitude, model):
    """Every sequence/layer/head's only-key row. Gradients are in full-batch mean loss units."""
    q, k, v, raw, c, gain, x = capture
    q, k, v, z = (tensor[:, :, 0].astype(jnp.float32) for tensor in (q, k, v, raw))
    grad = h[:, :, 0]
    readout = generated[:, :, 0]
    score = jnp.sum(q * k, axis=-1) / math.sqrt(q.shape[-1])
    argument = score_transform.apply(score, model.attention_score_transform)
    prefactor = score_transform.prefactor(score, model.attention_score_prefactor)
    powers = argument[..., None] ** jnp.arange(model.attention_degree + 1)
    weight = evaluate_polynomial(c[:, :, 0], argument)
    if prefactor is not None:
        powers = powers * prefactor[..., None]
        weight = weight * prefactor
    _, pullback = jax.vjp(expand, readout)
    dw_db = pullback(powers)[0] * scale
    # The only key gives dz/dw=v. Applying the RMSNorm Jacobian to v retains its radial component.
    rms2 = jnp.mean(z*z, axis=-1, keepdims=True)
    denominator = rms2 + model.rms_norm_eps
    dy_dw = gain[:, None] * (v - z * (jnp.mean(z*v, axis=-1, keepdims=True)/denominator)) / jnp.sqrt(denominator)
    rms_dy_dw = jnp.sqrt(jnp.mean(dy_dw*dy_dw, axis=-1))
    weight_grad = jnp.sum(grad * v, axis=-1)
    db = bias[:, :, 0]
    vv = jnp.sum(v*v, axis=-1)
    # A zero value vector makes its weight unidentifiable; consult value_rms > 0 for this field.
    native_weight = jnp.sum(z*v, axis=-1) / jnp.where(vv > 0, vv, 1.)
    native_error = jnp.sqrt(jnp.mean((z - weight[..., None] * v)**2, axis=-1))
    data = dict(score=score, native_weight_projection=native_weight, reconstructed_z_error_rms=native_error,
                component_values=jnp.stack([evaluate_polynomial(part, argument)
                                            for part in component_coefficients(readout, model)], axis=-1),
                weight=weight,
                pre_output_rms=jnp.sqrt(rms2[..., 0]), value_rms=jnp.sqrt(jnp.mean(v*v, axis=-1)),
                weight_gradient=weight_grad, weight_bias_jacobian_l2=jnp.linalg.norm(dw_db, axis=-1),
                output_weight_jacobian_rms=rms_dy_dw, bias_gradient_l2=jnp.linalg.norm(db, axis=-1))
    data["bias_jacobian_rms"] = data["weight_bias_jacobian_l2"] * rms_dy_dw
    if gates is not None:
        gate = gates[:, :, 0]
        data["amplitude_gradient_l2"] = jnp.linalg.norm(db * gate, axis=-1)
        x_norm = jnp.linalg.norm(x[:, :, 0].astype(jnp.float32), axis=-1)
        data["kernel_gradient_l2"] = (x_norm[..., None]
                                      * jnp.linalg.norm(db * amplitude[:, None] * (1-gate*gate), axis=-1))
    return {"first_token_" + name: value for name, value in data.items()}


class HeadTrace:
    def __init__(self, perturbations):
        self.perturbations = perturbations
        self.rows = []
        self.gates = []
        self.generated = []

    def readout(self, coefficients, gate):
        self.gates.append(gate)
        self.generated.append(coefficients)
        return coefficients + self.perturbations[1][len(self.gates)-1]

    def before_norm(self, q, k, v, z, operands, gain, x):
        c = operands.get("query_polynomial_coefficients")
        if c is None:
            c = jnp.broadcast_to(operands["polynomial_coefficients"], (*q.shape[:3], operands["polynomial_coefficients"].shape[-1]))
        layer = len(self.rows)
        self.rows.append((q, k, v, z, c, gain, x))
        return z + self.perturbations[0][0, layer].astype(z.dtype)

    def after_norm(self, y):
        return y + self.perturbations[0][1, len(self.rows)-1].astype(y.dtype)


def selected_geometry(capture, h, g, contribution, criterion, monitored, gates, amplitude,
                      generated, expand, scale, model):
    """Strongest row per monitored layer/order and same-position peer. The microbatch caller merges maxima."""
    q, k, v, z, c, gain, x = capture
    n_sequences, time, heads = q.shape[1:4]
    orders = contribution.shape[-1]
    ranking = jnp.abs(criterion[monitored]).transpose(0, 4, 1, 2, 3).reshape(len(monitored), orders, -1)
    sequence, position, head = jnp.unravel_index(ranking.argmax(axis=-1), (n_sequences, time, heads))
    def pairs(array):
        return jnp.stack((array, array), axis=-1)
    sequence = jnp.stack((sequence, (sequence + 1) % n_sequences), axis=-1)
    position, head = pairs(position), pairs(head)
    layer = jnp.broadcast_to(monitored[:, None, None], head.shape)
    order = jnp.broadcast_to(jnp.arange(orders)[None, :, None], head.shape)
    row = (layer, sequence, position, head)
    # [monitored layer,order,top or peer,keys,channel]
    keys, values = (x.transpose(0, 1, 3, 2, 4)[layer, sequence, head].astype(jnp.float32) for x in (k,v))
    query, grad, incoming, raw = (x[row].astype(jnp.float32) for x in (q,h,g,z))
    scores = jnp.einsum("...d,...kd->...k", query, keys, precision=PRECISION) / math.sqrt(q.shape[-1])
    valid = jnp.arange(time) <= position[..., None]
    scores = jnp.where(valid, scores, 0.)
    coeff = c[row].astype(jnp.float32)
    argument = score_transform.apply(scores, model.attention_score_transform)
    prefactor = score_transform.prefactor(scores, model.attention_score_prefactor)
    weight = evaluate_polynomial(coeff[..., None, :], argument)
    # Differentiate the actual factor/branch map in one stored coordinate for each selected row.
    selected_readout = generated[row]
    direction = jax.nn.one_hot(order, orders, dtype=jnp.float32) * scale
    _, dc = jax.jvp(expand, (selected_readout,), (direction,))
    basis = evaluate_polynomial(dc[..., None, :], argument)
    if prefactor is not None:
        weight, basis = weight * prefactor, basis * prefactor
    weight, basis = jnp.where(valid, weight, 0.), jnp.where(valid, basis, 0.)
    moment = jnp.einsum("...k,...kd->...d", basis, values, precision=PRECISION)
    hv = jnp.einsum("...d,...kd->...k", grad, values, precision=PRECISION)
    per_key = basis*hv
    mass = jnp.sum(jnp.abs(weight)*jnp.linalg.norm(values, axis=-1), axis=-1)
    reconstructed = jnp.einsum("...k,...kd->...d", weight, values, precision=PRECISION)
    detail = dict(sequence=sequence, position=position, head=head, order=order, layer=layer,
                criterion=criterion[(*row, order)], readout=selected_readout, bias=contribution[(*row, order)], z=raw, coefficients=coeff,
                reconstructed_z=reconstructed, g=incoming, h=grad, gain=gain[layer, head], moment=moment,
                moment_dot_h=jnp.sum(grad*moment, axis=-1), value_mass=mass,
                score=scores, attention_weight=weight, h_dot_v=jnp.where(valid, hv, 0.), key_bias_gradient=per_key)
    # Preserve both the flat parameter index and the polynomial order within its component.
    detail["coordinate"] = order
    if model.attention_coefficient_parameterization != "direct":
        parts = component_coefficients(selected_readout, model)
        second = order >= parts[0].shape[-1]
        detail.update(order=jnp.where(second, order - parts[0].shape[-1], order),
                      factor_family=second.astype(jnp.int32), factor_coefficients=jnp.concatenate(parts, axis=-1),
                      transformed_score=jnp.where(valid, argument, 0.))
        if prefactor is not None:
            detail["prefactor"] = jnp.where(valid, prefactor, 0.)
    if gates is not None:
        u = gates[(*row, order)]
        detail.update(gate=u, amplitude=amplitude[layer, head, order], x=x[layer, sequence, position],
                      kernel_multiplier=contribution[(*row, order)]*amplitude[layer, head, order]*(1-u*u))
    return detail


def make_probe(graph, model, *, first_token=False):
    from scaffolds.transformer.training.loop import cross_entropy_loss

    query_model = model.attention_coefficient_conditioning == "query"
    degree = model.attention_degree
    kind = model.attention_coefficient_parameterization
    def expand(readout):
        return query_polynomial_from_readout(readout, degree, kind, model.attention_coefficient_initialization)
    # For direct coefficients, the native readout hook sees c_r after both factorial scalings.
    # For factors and parallel branches the hook sees g=b+a*tanh(Wx) before expansion.
    scale = (1 / jnp.asarray([math.factorial(r) for r in range(degree+1)], jnp.float32)
             if kind == "direct" else 1.)
    layers = model.num_layers
    monitored = jnp.asarray(sorted({0, min(1, layers-1), layers//2, layers-1}))

    def forward(params, tokens, perturbations, batch_fraction):
        trace = HeadTrace(perturbations)
        ctx = head_output_probe.set(trace)
        read = readout_probe.set(trace.readout)
        try:
            logits = nnx.merge(graph, params)(tokens[:, :-1], deterministic=True)
        finally:
            readout_probe.reset(read)
            head_output_probe.reset(ctx)
        if len(trace.rows) != layers or len(trace.gates) != (layers if query_model else 0):
            raise ValueError("Missing polynomial head or gate in the diagnostic trace")
        captured = tuple(jnp.stack(parts) for parts in zip(*trace.rows, strict=True))
        gates = jnp.stack(trace.gates) if query_model else None
        generated = jnp.stack(trace.generated) if query_model else captured[4]
        return cross_entropy_loss(logits, tokens[:, 1:])*batch_fraction, (captured, gates, generated)

    differentiate = jax.value_and_grad(forward, argnums=(0, 2), has_aux=True)

    @jax.jit
    def measure(params, tokens, batch_fraction):
        shape = (2, layers, tokens.shape[0], tokens.shape[1]-1, model.num_heads, model.value_head_dim)
        gate_delta = jnp.zeros((*shape[1:-1], params["query_polynomial_bias"].shape[-1]), jnp.float32) if query_model else None
        (loss, (capture, gates, generated)), (direct, (cotangents, readout_grad)) = differentiate(
            params, tokens, (jnp.zeros(shape), gate_delta), batch_fraction)
        h, g = cotangents
        q,k,v = capture[:3]
        moments = jax.lax.map(lambda args: score_moments(*args, model), (q, k, v, h))
        _, pullback = jax.vjp(expand, generated)
        reconstructed = pullback(moments)[0] * scale
        bias = readout_grad * scale if query_model else reconstructed
        axes = (1, 2)
        contributions = {"bias": bias}
        sums = dict(nll=loss, reconstructed_bias=reconstructed.sum(axes), direct_bias=direct["query_polynomial_bias" if query_model else "polynomial_coefficients"][...])
        amplitude = None
        if query_model:
            amplitude = params["query_polynomial_amplitude"][...]
            x_norm = jnp.linalg.norm(capture[-1].astype(jnp.float32), axis=-1)
            contributions["amplitude"] = bias*gates
            sums.update(reconstructed_amplitude=(reconstructed*gates).sum(axes),
                        direct_amplitude=direct["query_polynomial_amplitude"][...],
                        direct_kernel=direct["query_polynomial_kernel"][...],
                        kernel_abs=(jnp.abs(bias*amplitude[:, None, None]*(1-gates*gates))*x_norm[..., None, None]).sum(axes),
                        gate_mean=gates.mean(axes)*batch_fraction,
                        gate_saturated=(jnp.abs(gates)>.99).mean(axes)*batch_fraction)
        largest, geometry = {}, {}
        for name, value in contributions.items():
            sums[name+"_signed"] = value.sum(axes)
            sums[name+"_abs"] = jnp.abs(value).sum(axes)
            flattened = jnp.abs(value).transpose(0,3,4,1,2).reshape(layers, model.num_heads, value.shape[-1], -1)
            largest[name] = jax.lax.top_k(flattened, min(8, flattened.shape[-1]))[0]
            geometry[name] = selected_geometry(capture, h, g, bias, value, monitored, gates, amplitude,
                                               generated, expand, scale, model)
        if first_token:
            sums.update(first_token_measurements(capture, h, bias, generated, expand, scale,
                                                 gates, amplitude, model))
            for name, cotangent in (("pre_rms", h), ("post_rms", g)):
                sums[f"first_token_{name}_cotangent_rms"] = jnp.sqrt(jnp.mean(cotangent[:, :, 0]**2, axis=-1))
        return sums, largest, geometry
    return measure
