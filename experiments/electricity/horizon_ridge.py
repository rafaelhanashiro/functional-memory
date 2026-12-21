"""Fixed ridge forecasts for the Electricity residual comparison."""
import hashlib

import numpy as np

from experiments.electricity import baselines, data

CONTEXT = 336
PATCH = 8
# Keep the residual penalty fixed across protocols. Direct ridge tunes it on validation.
RECIPE = dict(context=CONTEXT, patch=PATCH, alpha=1e-4, seed=11, block=0, batches=625, batch_size=1024,
              centering="prefix_mean", sampling="trailing_contexts", scale="train_sd")


def recipe(protocol):
    """Return the fixed residual fit settings used by a given scoring protocol."""
    data.check_protocol(protocol)
    return dict(RECIPE, scale="calibration_rms") if protocol == data.LEGACY else RECIPE.copy()


def _solve(batches):
    """Accumulate once, deriving the regressions for all shorter trailing histories."""
    xx = np.zeros((CONTEXT, CONTEXT))
    xy = np.zeros((CONTEXT, data.HORIZON))
    total = 0
    for x, y, scale in batches:
        inputs, mean = baselines.design(x)
        inputs /= scale[:, None]
        xx += inputs.T @ inputs
        xy += inputs.T @ ((y - mean) / scale[:, None])
        total += len(x)
    xx /= total
    xy /= total
    weights = np.zeros((CONTEXT // PATCH, CONTEXT, data.HORIZON), dtype=np.float32)
    for i, n in enumerate(range(PATCH, CONTEXT + 1, PATCH)):
        # Training windows share a target origin. Recenter the last n hours and
        # the targets about their own n-hour mean. For P = I - 11'/n these
        # normal equations have Gram P G P and RHS P (C - G 1/n).
        gram = xx[-n:, -n:]
        column = gram.mean(axis=1, keepdims=True)
        centered = gram - column - column.T + column.mean()
        rhs = xy[-n:] - column
        coef = np.linalg.solve(centered + RECIPE["alpha"] * np.eye(n), rhs - rhs.mean(axis=0))
        # Fold input centering and restoring the mean into one linear map.
        # At inference only the first n hours of a window may enter forecast i.
        weights[i, :n] = coef - coef.mean(axis=0) + 1.0 / n
    if not np.isfinite(weights).all():
        raise ValueError("Nonfinite ridge fit")
    return weights


def fit(series, *, protocol=data.SPLIT_VARIANCE):
    """Use the same training windows and error scales as the neural forecasts."""
    settings = recipe(protocol)
    train = np.zeros((len(series), data.TRAIN_END), dtype=series.dtype)
    train[data.TRAIN_IDS] = series[data.TRAIN_IDS, :data.TRAIN_END]
    sample = data.Sampler(train, data.TRAIN_IDS, CONTEXT, protocol=protocol)
    weights = _solve(sample.batches(settings["seed"], settings["block"], settings["batches"], settings["batch_size"]))
    return weights, {**settings, "examples": settings["batches"] * settings["batch_size"],
                     "weights_sha256": hashlib.sha256(weights.tobytes()).hexdigest()}


def predict(x, weights, *, last_only):
    """Forecast the next 96 hours from each causal prefix, or just the last one."""
    import jax.numpy as jnp
    hours = x.shape[1]
    if hours < PATCH or hours > CONTEXT or hours % PATCH:
        raise ValueError("Ridge history must contain 1 to 42 complete eight-hour patches")
    positions = hours // PATCH
    if last_only:
        return x @ jnp.asarray(weights[positions - 1, :hours])
    return jnp.einsum("bt,pth->bph", x, weights[:positions, :hours])
