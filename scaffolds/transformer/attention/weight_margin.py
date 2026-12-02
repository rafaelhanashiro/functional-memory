"""Exact, query-balanced margin on signed polynomial weights during training."""
from contextlib import contextmanager
from contextvars import ContextVar
import math

import jax
import jax.numpy as jnp

active = ContextVar("attention_weight_margin", default=None)


def penalty(weights, delta):
    # Explicit zero subgradient at an exact root.
    magnitude = jax.lax.stop_gradient(jnp.sign(weights)) * weights
    gap = jnp.maximum(delta - magnitude, 0.)
    return gap * gap / (2 * delta)


def dense_rows(q, k, coefficients, delta):
    """Small reference, returning sums over visible keys in [batch, head, query] order."""
    scores = jnp.einsum("bthd,bihd->bhti", q.astype(jnp.float32), k.astype(jnp.float32),
                        precision=jax.lax.Precision.HIGHEST) / math.sqrt(q.shape[-1])
    valid = jnp.arange(q.shape[1])[:, None] >= jnp.arange(k.shape[1])
    scores = jnp.where(valid, scores, 0.)
    c = coefficients.transpose(0, 2, 1, 3)
    w = jnp.zeros_like(scores)
    for order in reversed(range(c.shape[-1])):
        w = w * scores + c[..., order, None]
    return jnp.where(valid, penalty(w, delta[None, :, None, None]), 0.).sum(-1)


class Margin:
    def __init__(self, thresholds):
        self.thresholds = thresholds
        self.layers = []

    def operands(self, q, params):
        c = params.get("query_polynomial_coefficients")
        if c is None:
            c = params["polynomial_coefficients"]
        c = jnp.broadcast_to(c, (*q.shape[:3], c.shape[-1]))
        return c, jnp.asarray(self.thresholds[len(self.layers)], jnp.float32)

    def add(self, rows):
        from scaffolds.transformer.training import telemetry

        value = (rows / jnp.arange(1, rows.shape[-1] + 1)).mean()
        telemetry.record("weight_margin_penalty", jax.lax.stop_gradient(value), "mean")
        self.layers.append(value)

    def mean(self):
        if len(self.layers) != len(self.thresholds):
            raise ValueError("Missing layers in polynomial weight-margin loss")
        return jnp.stack(self.layers).mean()


@contextmanager
def collect(thresholds):
    collector = Margin(thresholds) if thresholds else None
    token = active.set(collector)
    try:
        yield collector
    finally:
        active.reset(token)
