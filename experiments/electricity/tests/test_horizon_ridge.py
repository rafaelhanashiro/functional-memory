"""Ridge equivalence, training-only fitting and causal prediction."""
import hashlib

import jax.numpy as jnp
import numpy as np
import pytest

from experiments.electricity import baselines, data, horizon_ridge as ridge


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(17)
    x = rng.normal(100, 10, (512, 336)).astype(np.float32)
    y = rng.normal(100, 10, (512, 96)).astype(np.float32)
    scale = rng.uniform(20, 120, len(x)).astype(np.float32)
    return x, y, scale, ridge._solve([(x, y, scale)])


def test_ridge_matches_separate_fits(sample):
    x, y, scale, weights = sample
    assert weights.shape == (42, 336, 96) and weights.dtype == np.float32
    for n in (8, 24, 96, 192, 336):
        inputs, mean = baselines.design(x[:, -n:])
        inputs /= scale[:, None]
        targets = (y - mean) / scale[:, None]
        coef = np.linalg.solve(inputs.T @ inputs / len(x) + 1e-4 * np.eye(n), inputs.T @ targets / len(x))
        reference = baselines.predict_ridge(x[:4, :n], coef)
        np.testing.assert_allclose(x[:4] @ weights[n // 8 - 1], reference, rtol=3e-6, atol=1e-4)


def test_ridge_prefix_causality(sample):
    x, _, _, weights = sample
    x = jnp.asarray(x[:3])
    full = ridge.predict(x, weights, last_only=False)
    assert full.shape == (3, 42, 96)
    for n in (8, 96, 192, 336):
        last = ridge.predict(x[:, :n], weights, last_only=True)
        np.testing.assert_allclose(full[:, n // 8 - 1], last, atol=2e-4)
        changed = ridge.predict(x.at[:, n:].set(-1e6), weights, last_only=False)
        np.testing.assert_array_equal(full[:, :n // 8], changed[:, :n // 8])
    with pytest.raises(ValueError):
        ridge.predict(x[:, :25], weights, last_only=True)


def test_ridge_fit_excludes_unseen_data(monkeypatch):
    monkeypatch.setitem(ridge.RECIPE, "batches", 1)
    x = np.full((321, data.TRAIN_END + 96), np.nan, dtype=np.float32)
    x[data.TRAIN_IDS, :data.TRAIN_END] = np.arange(data.TRAIN_END)
    weights, metadata = ridge.fit(x)
    assert metadata["examples"] == 1024
    assert metadata["weights_sha256"] == hashlib.sha256(weights.tobytes()).hexdigest()
    assert np.isfinite(weights).all()


@pytest.mark.parametrize("protocol, scale", [(data.SPLIT_VARIANCE, "train_sd"), (data.LEGACY, "calibration_rms")])
def test_direct_and_residual_ridge_use_same_protocol(monkeypatch, protocol, scale):
    """Compare the full-context maps for the same penalty and one batch."""
    x = np.random.default_rng(12).random((321, data.VAL_END), dtype=np.float32)
    batches = data.Sampler.batches

    def one_batch(self, seed, block, steps, size):
        return batches(self, seed, block, 1, size)

    monkeypatch.setattr(data.Sampler, "batches", one_batch)
    monkeypatch.setitem(ridge.RECIPE, "batches", 1)
    monkeypatch.setattr(data, "RIDGE", (ridge.RECIPE["alpha"],))
    direct, fit = baselines.fit_ridge(x, ridge.CONTEXT, protocol=protocol)
    weights, metadata = ridge.fit(x, protocol=protocol)
    assert fit["examples"] == metadata["examples"] == 1024
    assert metadata["scale"] == scale
    assert metadata["alpha"] == fit["selected_alpha"] == 1e-4
    validation = data.panel(x, "validation", ridge.CONTEXT, protocol=protocol)
    pred = baselines.predict_ridge(validation.history, direct)
    np.testing.assert_allclose(validation.history[:8] @ weights[-1], pred[:8], rtol=1.e-5, atol=1.e-5)
    assert validation.scores(pred)["mse"] == pytest.approx(fit["validation_mse"]["0.0001"])
