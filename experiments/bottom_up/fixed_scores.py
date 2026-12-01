"""Learn one positive attention curve from sampled next colors at scores 0, 1, 2."""

import hashlib
from itertools import permutations

import jax
import jax.numpy as jnp
import numpy as np
import optax

from scaffolds.transformer.attention.nonnegative_polynomial import (
    static_square_coefficients,
    taylor_square_factors,
)


RULE_WEIGHTS = {"independent": (1, 3, 9), "redundant": (1, 9, 9)}
COLOR_PERMUTATIONS = np.asarray(list(permutations(range(3))), dtype=np.uint8)


def sample_stream(rule, seed, examples):
    """Each uint8 row contains colors at scores 0, 1, 2 followed by the sampled color."""
    weights = np.asarray(RULE_WEIGHTS[rule], dtype=np.float64)
    color_seed, target_seed = np.random.SeedSequence(seed).spawn(2)
    color_rng = np.random.Generator(np.random.PCG64(color_seed))
    target_rng = np.random.Generator(np.random.PCG64(target_seed))
    colors = COLOR_PERMUTATIONS[color_rng.integers(len(COLOR_PERMUTATIONS), size=examples)]
    thresholds = np.cumsum(weights)[:-1] / weights.sum()
    score_indices = np.searchsorted(thresholds, target_rng.random(examples), side="right")
    targets = colors[np.arange(examples), score_indices]
    stream = np.column_stack((colors, targets))
    identity = {
        "generator": "numpy_pcg64_fixed_scores_v1",
        "seed": seed,
        "examples": examples,
        "color_permutations_sha256": hashlib.sha256(colors.tobytes()).hexdigest(),
        "target_colors_sha256": hashlib.sha256(targets.tobytes()).hexdigest(),
        "training_stream_sha256": hashlib.sha256(stream.tobytes()).hexdigest(),
        "target_counts_by_score": np.bincount(score_indices, minlength=3).tolist(),
    }
    return stream, identity


def initial_parameters(model):
    if model == "exp":
        return jnp.zeros((1,), dtype=jnp.float32)
    if model == "poly4":
        return jnp.asarray(taylor_square_factors(4), dtype=jnp.float32)
    raise ValueError(f"Unknown fixed-score head {model!r}")


def log_weights(model, parameters):
    """Unnormalized log weights on the three fixed scores, with a unit initial exp scale."""
    scores = jnp.arange(3, dtype=jnp.float32)
    if model == "exp":
        return jnp.exp(parameters[0]) * scores
    if model == "poly4":
        coefficients = static_square_coefficients(parameters, 4)
        return jnp.log(jnp.polyval(coefficients[::-1], scores, unroll=5))
    raise ValueError(f"Unknown fixed-score head {model!r}")


def sampled_loss(model, parameters, batch):
    """Categorical next-color NLL with a fixed color readout and no trainable color biases."""
    log_probs = jax.nn.log_softmax(log_weights(model, parameters))
    matches = batch[:, :3] == batch[:, 3, None]
    return -jnp.sum(jnp.where(matches, log_probs, 0.0)) / batch.shape[0]


def fit(rule, model, seed, *, batch_size=64, steps=2000, eval_every=10,
        learning_rate=.01, min_learning_rate=.001):
    """Return eval rows and the identity of the sampled labels and permuted color contexts."""
    if min(batch_size, steps, eval_every) < 1 or not 0 < min_learning_rate <= learning_rate:
        raise ValueError("Require positive run lengths and 0 < min_learning_rate <= learning_rate")
    stream, identity = sample_stream(rule, seed, steps * batch_size)
    initial = initial_parameters(model)
    schedule = optax.cosine_decay_schedule(learning_rate, max(steps - 1, 1),
                                           alpha=min_learning_rate / learning_rate)
    optimizer = optax.adam(schedule, b1=.9, b2=.999, eps=1e-8)
    gradient = jax.grad(sampled_loss, argnums=1)

    def update(state, batch):
        params, opt_state = state
        updates, opt_state = optimizer.update(gradient(model, params, batch), opt_state, params)
        params = optax.apply_updates(params, updates)
        return (params, opt_state), params

    report_steps = np.unique(np.append(np.arange(0, steps + 1, eval_every), steps))

    @jax.jit
    def train(batches):
        _, trajectory = jax.lax.scan(update, (initial, optimizer.init(initial)), batches)
        trajectory = jnp.concatenate((initial[None], trajectory))
        return trajectory[report_steps]

    parameters = train(jnp.asarray(stream.reshape(steps, batch_size, 4)))

    # The score kernel uses the same FP32 coefficients as the model. Compute population
    # KL from its three logits in FP64 so near-perfect predictions retain their precision.
    @jax.jit
    def evaluate(snapshot):
        logits = jax.vmap(lambda p: log_weights(model, p))(snapshot).astype(jnp.float64)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        truth = jnp.asarray(RULE_WEIGHTS[rule], dtype=jnp.float64)
        truth = truth / truth.sum()
        kl = jnp.sum(truth * (jnp.log(truth) - log_probs), axis=-1)
        return jnp.exp(log_probs), jnp.exp(logits - logits[:, :1]), kl

    with jax.enable_x64():
        probabilities, ratios, divergence = map(np.asarray, evaluate(parameters))
    parameters = np.asarray(parameters)
    if not all(np.all(np.isfinite(x)) for x in (parameters, probabilities, ratios, divergence)):
        raise FloatingPointError("Nonfinite fixed-score trajectory")
    rows = [
        {"step": int(step), "examples": int(step) * batch_size, "population_kl": float(kl),
         "probabilities": prob.tolist(), "relative_weights": rel.tolist(), "parameters": param.tolist()}
        for step, prob, rel, kl, param in zip(report_steps, probabilities, ratios, divergence, parameters, strict=True)
    ]
    return rows, identity
