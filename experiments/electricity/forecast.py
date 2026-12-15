"""Forecast at all causal positions, one sampled position or just the last."""
from flax import nnx
import jax
import jax.numpy as jnp

from scaffolds.transformer.training.forecast import make_update


def features(x, patch):
    """Each token uses the mean and scale through the end of its own patch."""
    pieces = x.reshape(len(x), -1, patch)
    count = patch * jnp.arange(1, pieces.shape[1] + 1, dtype=jnp.float32)[None, :, None]
    mean = jnp.cumsum(jnp.sum(pieces, axis=2, keepdims=True), axis=1) / count
    second = jnp.cumsum(jnp.sum(pieces ** 2, axis=2, keepdims=True), axis=1) / count
    variance = jnp.maximum(second - mean ** 2, 0.)
    scale = jnp.sqrt(variance + 0.01 * second + 1.e-6)
    return (pieces - mean) / scale, mean, scale


def targets(x, y, patch):
    """The j-th target begins immediately after the j-th patch, even inside the history."""
    starts = jnp.arange(patch, x.shape[1] + 1, patch)
    indices = starts[:, None] + jnp.arange(y.shape[1])
    return jnp.concatenate((x, y), axis=1)[:, indices]


def functions(graphdef, patch, objective, *, constant_feature=False, ridge_weights=None):
    if objective not in ("last", "all", "random"):
        raise ValueError(f"Unknown objective {objective}")

    def forward(params, x, last_only):
        tokens, offset, scale = features(x, patch)
        if constant_feature:
            # A fixed coordinate gives even a flat first patch a nonzero input
            # at initialization, without using any future observations.
            tokens = jnp.concatenate([tokens, jnp.ones_like(tokens[:, :, :1])], axis=-1)
        output = nnx.merge(graphdef, params)(tokens, last_only=last_only)
        if last_only:
            offset, scale = offset[:, -1], scale[:, -1]
        if ridge_weights is not None:
            from experiments.electricity.horizon_ridge import predict
            offset = predict(x, ridge_weights, last_only=last_only)
        return offset + scale * output

    def loss(params, x, y, customer_scale, position=None):
        pred = forward(params, x, objective == "last")
        truth = y if objective == "last" else targets(x, y, patch)
        if objective == "random":
            if position is None or position.shape != (len(x),):
                raise ValueError("Expected one sampled patch per example")
            index = (jnp.arange(len(x)), position)
            pred, truth = pred[index], truth[index]
        error = (pred - truth).reshape(len(x), -1) / customer_scale[:, None]
        return jnp.mean(jnp.square(error))

    return make_update(loss), jax.jit(lambda p, x: forward(p, x, True)), forward, loss
