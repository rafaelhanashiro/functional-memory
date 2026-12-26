"""Causal prefix normalization and dense point/quantile forecasting."""
from __future__ import annotations

from flax import nnx
import jax
import jax.numpy as jnp
import optax

from scaffolds.transformer.models.architectures.patch_decoder import PatchDecoder
from scaffolds.transformer.training.forecast import make_update
from scaffolds.transformer.training.state import TrainState


# FP32 can store the Bitcoin readings (~2e20) and their standard deviation,
# but squaring them overflows. Store every sum of squares in the same binary
# units, independent of the data, so merging prefixes stays strictly causal.
_SD_UNIT = 2.0**32


def _square(delta):
    # Without the barrier XLA can square delta first and apply the scale
    # afterwards, overflowing even when the scaled result is representable.
    scaled = jax.lax.optimization_barrier(delta * (1.0 / _SD_UNIT))
    return jnp.square(scaled)


def _population_sd(scaled_ss, n):
    var = scaled_ss / jnp.maximum(n, 1)
    return _SD_UNIT * jnp.sqrt(jnp.maximum(var, 1e-12 / _SD_UNIT**2))


def _combine(left, right):
    """Parallel Welford merge of disjoint sets of observed readings."""
    n, mu, ss = left
    m, other, tt = right
    delta = other - mu
    fraction = m / jnp.maximum(n + m, 1)
    return n + m, mu + fraction * delta, ss + tt + (n * fraction) * _square(delta)


def inputs(values, observed, patch):
    """Use one causal mean and population SD through each patch's final timestamp."""
    if values.ndim != 2 or values.shape != observed.shape or values.shape[1] % patch:
        raise ValueError("Expected aligned [batch, patches * patch] inputs")
    mask = observed.reshape(len(values), -1, patch).astype(bool)
    x = jnp.where(mask, values.astype(jnp.float32).reshape(mask.shape), 0.)
    n = jnp.sum(mask, axis=-1, keepdims=True, dtype=jnp.float32)
    # Center before summation so a large constant offset does not destroy small fluctuations.
    anchor = jnp.take_along_axis(x, jnp.argmax(mask, axis=-1, keepdims=True), axis=-1)
    mu = anchor + jnp.where(mask, x - anchor, 0.).sum(-1, keepdims=True) / jnp.maximum(n, 1.)
    ss = jnp.where(mask, _square(x - mu), 0.).sum(-1, keepdims=True)
    count, mean, m2 = jax.lax.associative_scan(_combine, (n, mu, ss), axis=1)
    sigma = _population_sd(m2, count)
    z = jnp.where(mask, jnp.clip((x - mean) / sigma, -100., 100.), 0.)
    features = jnp.concatenate((z, ~mask, mask), axis=-1)
    return features, n[..., 0] > 0, mean, sigma, count


def objective(raw, values, observed, mean, sigma, count, patch):
    """Average over valid (origin, horizon) pairs, excluding missing targets."""
    horizon = raw.shape[-2]
    if values.shape[1] != raw.shape[1] * patch + horizon or values.shape != observed.shape:
        raise ValueError("Need one full forecast chunk beyond the last input patch")
    starts = patch * (1 + jnp.arange(raw.shape[1]))
    ids = starts[:, None] + jnp.arange(horizon)
    target_mask = observed[:, ids] & (count >= 2)
    y = jnp.where(target_mask, values[:, ids], mean)
    # The sampled training window includes the final target chunk. A flat
    # history with a subsequent jump must not divide its error by 1e-6.
    # This scalar only weights errors. Forecasts never access future statistics.
    window = values.astype(jnp.float32)
    n = observed.sum(axis=1, keepdims=True)
    origin = mean[:, -1, :]
    centered = jnp.where(observed, window - origin, 0.)
    shift = centered.sum(axis=1, keepdims=True) / jnp.maximum(n, 1)
    ss = jnp.where(observed, _square(centered - shift), 0.).sum(axis=1, keepdims=True)
    window_sd = _population_sd(ss, n)
    divisor = jnp.maximum(jax.lax.stop_gradient(window_sd[:, None, :]), sigma)
    errors = ((y - mean)[..., None] - sigma[..., None] * raw) / divisor[..., None]
    point = optax.huber_loss(errors[..., 0], delta=5.)
    e = errors[..., 1:]
    q = jnp.arange(1, 10, dtype=jnp.float32) / 10.
    pinball = jnp.maximum(q * e, (q - 1.) * e).mean(-1)
    loss = jnp.where(target_mask, point + 2. * pinball, 0.)
    return loss.sum() / jnp.maximum(1, target_mask.sum())


def functions(graph, cfg):
    def loss(params, values, observed):
        tokens, valid, mean, sigma, count = inputs(
            values[:, :-cfg.horizon], observed[:, :-cfg.horizon], cfg.patch)
        raw = nnx.merge(graph, params)(tokens, valid)
        return objective(raw, values, observed, mean, sigma, count, cfg.patch)

    def predict(params, values, observed):
        tokens, valid, mean, sigma, _ = inputs(values, observed, cfg.patch)
        raw = nnx.merge(graph, params)(tokens, valid, last_only=True)
        return mean[:, -1:, :] + sigma[:, -1:, :] * raw

    return make_update(loss), jax.jit(predict), loss


def initialize(cfg, seed, optim):
    rate = optax.warmup_cosine_decay_schedule(
        0., optim["learning_rate"], optim["warmup_steps"], optim["total_steps"],
        end_value=optim["min_learning_rate"])
    # One group including gains, log-scales, bias vectors and BEA parameters.
    tx = optax.chain(optax.clip_by_global_norm(optim["clip"]),
                     optax.adamw(rate, b1=optim["beta1"], b2=optim["beta2"],
                                 eps=optim["eps"], weight_decay=optim["weight_decay"]))
    graph, params = nnx.split(PatchDecoder(cfg, seed), nnx.Param)
    state = TrainState.create(graph, params=params, tx=tx)
    return state.replace(step=jnp.asarray(0, jnp.int32)), rate
