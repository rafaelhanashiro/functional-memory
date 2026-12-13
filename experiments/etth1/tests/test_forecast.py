"""Regression checks for the forecast readout, partial batches and resumability."""
import jax
import jax.numpy as jnp
from flax import nnx
import numpy as np
import pytest

from experiments.etth1 import forecast
from experiments.etth1.prepare import neural_config
from scaffolds.transformer.models.architectures.continuous import create_continuous_state
from scaffolds.transformer.training.checkpointing import state_sha256


def test_forecast_offsets_do_not_change_observed_levels_in_residual_control():
    x = np.arange(18).reshape(3, 6)
    none, zero = forecast.input_patches(x, 2, "none")
    raw, skip = forecast.input_patches(x, 2, "residual")
    centered, offset = forecast.input_patches(x, 2, "last")
    assert zero == 0
    np.testing.assert_array_equal(none, raw)
    np.testing.assert_array_equal(skip, x[:, -1:])
    np.testing.assert_array_equal(offset, skip)
    np.testing.assert_array_equal(centered.reshape(x.shape) + offset, x)


def test_epoch_covers_all_origins_once():
    x = np.arange(11).reshape(-1, 1)
    def order(epoch):
        return np.concatenate([a[mask, 0] for a, _, mask in forecast.batches(x, x, 4, 11, epoch)])
    np.testing.assert_array_equal(np.sort(order(1)), x[:, 0])
    np.testing.assert_array_equal(order(2), order(2))
    assert not np.array_equal(order(1), order(2))


@pytest.mark.parametrize("variant", ["softmax", "exp", "static", "query"])
def test_forecast_resume_and_readout(variant, tmp_path):
    cfg = neural_config(variant, 11, 32, 8, 4, "last")
    cfg.model.num_layers = 1
    cfg.optim.warmup_steps = 1
    state = create_continuous_state(cfg, input_dim=4, output_dim=8)
    state = state.replace(step=jnp.asarray(0, dtype=jnp.int32))
    update, predict = forecast.functions(state.graphdef, 4, "last")
    rng = np.random.default_rng(5)
    x = rng.normal(size=(3, 32)).astype(np.float32)
    y = rng.normal(size=(3, 8)).astype(np.float32)
    mask = np.array([True, True, False])
    output = predict(state.params, x)
    model = nnx.merge(state.graphdef, state.params)
    expected = model((x - x[:, -1:]).reshape(3, 8, 4))[:, -1, :] + x[:, -1:]
    np.testing.assert_allclose(output, expected, atol=1e-5)
    np.testing.assert_allclose(predict(state.params, x + 10), output + 10, atol=1e-5)
    new, stats = update(state, x, y, mask)
    np.testing.assert_allclose(stats[0], np.mean((output[:2] - y[:2]) ** 2), rtol=1e-5)
    forecast.save(tmp_path, new)
    restored = forecast.restore(tmp_path, state)
    assert state_sha256(restored) == state_sha256(new)
    resumed, _ = update(restored, x, y, mask)
    direct, _ = update(new, x, y, mask)
    assert int(resumed.step) == 2
    np.testing.assert_allclose(predict(resumed.params, x), predict(direct.params, x), atol=1e-5)
    assert np.isfinite(jax.device_get(stats)).all()
