"""B1 forecasts use the same trainable day projections and the same causal history."""
from dataclasses import replace

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.electricity import forecast, prepare_horizon
from scaffolds.transformer.attention.backends.selection import resolve_config_backend
from scaffolds.transformer.models.architectures.continuous import create_continuous_state
from scaffolds.transformer.training.forecast import forecast_runtime


def _config(variant, *, reference):
    cfg = prepare_horizon.recipe(variant, 4, "direct", 11)
    if reference:
        cfg.model = replace(cfg.model, attention_backend="blocked")
    return cfg


def test_b1_device_and_projections():
    cfg = _config("b1_base", reference=False)
    with pytest.raises(ValueError, match="sm90"):
        resolve_config_backend(cfg, platform="cpu")
    assert resolve_config_backend(cfg, platform="cuda") == "fused"
    x = jnp.array(np.random.default_rng(4).normal(size=(3, 7, 9)), dtype=jnp.float32)
    def model(variant):
        state = create_continuous_state(_config(variant, reference=True), input_dim=9, output_dim=96)
        return nnx.merge(state.graphdef, state.params)
    base, query, both = [model(v) for v in ("b1_base", "b1_query", "b1_coeff")]
    np.testing.assert_allclose(both(x), query(x), atol=2e-6)
    for m in (base, query, both):
        m.b1_kernel[...] = jnp.full_like(m.b1_kernel[...], .15)
    pred = both(x)
    assert float(jnp.max(jnp.abs(pred - query(x)))) > 1e-5
    np.testing.assert_allclose(pred[:, 2], both(x[:, :3], last_only=True), atol=2e-5)
    both.day_embedding[...] = both.day_embedding[...].at[1].add(1.)
    diff = both(x) - pred
    assert float(jnp.max(jnp.abs(diff[..., 24:48]))) > 1e-5
    np.testing.assert_allclose(diff[..., :24], 0, atol=1e-6)
    np.testing.assert_allclose(diff[..., 48:], 0, atol=1e-6)
    query.day_embedding[...] = jnp.zeros_like(query.day_embedding[...])
    np.testing.assert_allclose(base(x), query(x), atol=2e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("variant", ["b1_base", "b1_query", "b1_coeff"])
def test_fused_forecast_update(variant):
    if jax.default_backend() != "gpu":
        pytest.skip("Requires an H100")
    cfg = _config(variant, reference=False)
    assert forecast_runtime(cfg) == {"attention_backend": "fused", "attention_implementation": "triton_b1",
                                      "attention_b1_dot_precision": "ieee"}
    state = create_continuous_state(cfg, input_dim=9, output_dim=96)
    ref = create_continuous_state(_config(variant, reference=True), input_dim=9, output_dim=96)
    update, predict, _, loss = forecast.functions(state.graphdef, 8, "all", constant_feature=True)
    _, predict_ref, _, loss_ref = forecast.functions(ref.graphdef, 8, "all", constant_feature=True)
    rng = np.random.default_rng(2)
    x, y, scale = (rng.normal(size=(64, n)).astype("f") for n in (336, 96, 1))
    batch = (x, y, np.abs(scale[:, 0]) + 1)
    # Fresh projections are exactly zero. Check learning in both branches after warmup begins.
    for _ in range(2):
        state, stats = update(state, *batch)
        assert np.isfinite(np.asarray(stats)).all()
    assert np.all(np.linalg.norm(np.asarray(state.params["b1_kernel"][...]), axis=-2) > 0)
    np.testing.assert_allclose(predict(state.params, x), predict_ref(state.params, x), rtol=1e-4, atol=1e-5)
    got = jax.jit(jax.value_and_grad(loss))(state.params, *batch)
    want = jax.jit(jax.value_and_grad(loss_ref))(state.params, *batch)
    np.testing.assert_allclose(got[0], want[0], rtol=1e-5)
    for name in ("b1_kernel", "b1_bias", "b1_cutoff_bias") + (() if variant == "b1_base" else ("day_embedding",)):
        g, r = [np.asarray(result[1][name][...]) for result in (got, want)]
        assert np.linalg.norm(g - r) < 1e-4 * np.linalg.norm(r), name
