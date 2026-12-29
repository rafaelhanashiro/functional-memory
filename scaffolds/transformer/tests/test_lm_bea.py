"""LM two-band normalization, parameter ownership and the fused training path."""
from dataclasses import replace
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.transformer.attention import b1, bea
from scaffolds.transformer.configs import validate_config
from scaffolds.transformer.models import model_parameter_count
from scaffolds.transformer.tests.test_training import tiny_config
from scaffolds.transformer.training import loop
from scaffolds.transformer.training.optim import make_optimizer
from scaffolds.transformer.training.state import create_state

MODES = ("tpa_l1", "tpa_l2", "tpa_geom", "mos", "exp_l2", "exp_geom")


def _dense(mode, q, k, v, x, kernel, bias, theta):
    """Use normalized probabilities times effective key count^(alpha/2)."""
    score = jnp.einsum("bthd,bshd->bhts", q, k, precision="highest") / math.sqrt(q.shape[-1])
    causal = jnp.tril(jnp.ones(score.shape[-2:], bool))
    masked = jnp.where(causal, score, -jnp.inf)
    a = bias + jnp.einsum("btd,hdp->bthp", x, kernel, precision="highest") / math.sqrt(x.shape[-1])
    out = 0.
    for i, power in enumerate((8, 1)):
        if mode.startswith("tpa_"):
            phi = jax.nn.relu(1 + masked - masked.max(-1, keepdims=True)) ** power
            prob = phi / phi.sum(-1, keepdims=True)
        else:
            prob = jax.nn.softmax(power * masked, axis=-1)
        if mode.endswith("_geom"):
            alpha = jax.nn.sigmoid(4 * theta[:, i])[None, :, None, None]
        else:
            alpha = 1. if mode.endswith("_l2") else 0.
        weights = prob * jnp.sum(prob**2, axis=-1, keepdims=True) ** (-alpha / 2)
        out += a[..., i:i + 1] * jnp.einsum("bhts,bshd->bthd", weights, v, precision="highest")
    return out


def _check_attention(mode, *, fused):
    rng = np.random.default_rng(53)
    shape = (1, 2048, 2, 64) if fused else (1, 11, 2, 8)
    dtype = jnp.bfloat16 if fused else jnp.float32
    # Dyadic inputs keep the compact kernel's cutoff and ties reproducible.
    q, k = [jnp.asarray(np.clip(np.rint(rng.normal(size=shape) * 16), -48, 48) / divisor, dtype)
            for divisor in (64, 16)]
    v, seed = [jnp.asarray(rng.normal(size=shape), dtype) for _ in range(2)]
    x = jnp.asarray(rng.normal(size=(*shape[:2], 16)), dtype)
    kernel = jnp.asarray(rng.normal(size=(2, 16, 2)), jnp.float32)
    bias = jnp.array([[1., -.25], [-.3, .7]], jnp.float32)
    theta = jnp.array([[.17, -.26], [-.28, .19]], jnp.float32) if mode.endswith("_geom") else None

    def actual(q, k, v, x, kernel, bias, theta):
        return b1.attention(q, k, v, x, mode=mode, cutoff=None, b1_kernel=kernel, b1_bias=bias,
                            b1_theta=theta, fused_precision="mixed" if fused else None)

    def evaluate(fn, inputs, cotangent):
        result, pullback = jax.vjp(fn, *inputs)
        return (result, *pullback(cotangent.astype(result.dtype)))

    args = (q, k, v, x, kernel, bias, theta)
    got = jax.jit(evaluate, static_argnums=0)(actual, args, seed)
    with jax.enable_x64(not fused):
        reference = jnp.float32 if fused else jnp.float64
        precise = jax.tree.map(lambda t: t.astype(reference), args)
        # Keep the independent dense oracle eager. Compiling that whole VJP
        # on Blackwell hits an XLA layout-normalization error for the broadcast
        # causal mask. The actual fused path above stays jitted.
        want = evaluate(lambda *ts: _dense(mode, *ts), precise, seed.astype(reference))
    labels = ("output", "dq", "dk", "dv", "dx", "dW", "db", "dtheta")
    for name, value, target in zip(labels, got, want, strict=True):
        if target is None:
            assert value is None
            continue
        a, b = np.asarray(value, np.float64), np.asarray(target, np.float64)
        assert np.linalg.norm(b) > 0 and np.isfinite(a).all(), name
        tolerance = (0.004 if value.dtype == jnp.bfloat16 else 2e-4) if fused else 2e-5
        assert np.linalg.norm(a - b) / np.linalg.norm(b) < tolerance, name


@pytest.mark.parametrize("mode", MODES)
def test_lm_bea_reference(mode):
    _check_attention(mode, fused=False)


@pytest.mark.parametrize("mode", MODES)
def test_lm_bea_initialization_and_optimizer(tmp_path, mode):
    cfg = tiny_config(tmp_path)
    cfg.model = replace(cfg.model, attention_backend="blocked", attention_blocked_implementation="strips",
                        attention_b1=mode, attention_normalization=False, qk_head_dim=4, value_head_dim=4,
                        qk_norm=True, qk_norm_type="rms_norm", qk_norm_sharing="per_layer",
                        qk_norm_head_scale=True, qk_norm_head_scale_initial=.25,
                        initialization="transformer_truncated_reference")
    validate_config(cfg)
    m = cfg.model
    control = replace(m, attention_b1="none", attention_normalization=True)
    geometric = mode.endswith("_geom")
    expected = m.num_layers * m.num_heads * 2 * (m.hidden_size + 1 + int(geometric))
    assert model_parameter_count(m) - model_parameter_count(control) == expected
    state = create_state(cfg, jax.random.key(13))
    params = state.params
    np.testing.assert_allclose(params["qk_norm_head_log_scale"][...], math.log(.25))
    np.testing.assert_array_equal(params["b1_kernel"][...], 0.)
    np.testing.assert_array_equal(params["b1_bias"][...], np.tile([1., 0.], (m.num_layers, m.num_heads, 1)))
    assert "b1_cutoff_bias" not in params and ("b1_theta" in params) == geometric
    if geometric:
        assert params["b1_theta"].shape == (m.num_layers, m.num_heads, 2)
        np.testing.assert_array_equal(params["b1_theta"][...], 0.)
    batch = jnp.arange(20).reshape(4, 5) % 16
    after, loss, _ = loop.train_step(state, batch, jax.random.key(2), check_all_gradients=True)
    assert np.isfinite(float(loss))
    assert np.all(np.any(np.asarray(after.params["b1_kernel"][...]) != 0., axis=(0, 1, 2)))
    if geometric:
        learned = np.asarray(after.params["b1_theta"][...])
        assert np.any(learned[..., 0] != 0.)
        np.testing.assert_array_equal(learned[..., 1], 0.)  # broad band initially has zero weight
        params["b1_theta"][...] = jnp.ones_like(params["b1_theta"][...])
    params["b1_kernel"][...] = jnp.ones_like(params["b1_kernel"][...])
    optimizer = make_optimizer(cfg)
    updates, _ = optimizer.update(jax.tree.map(jnp.zeros_like, params), optimizer.init(params), params)
    assert np.all(np.asarray(updates["b1_kernel"][...]) < 0.)
    np.testing.assert_array_equal(updates["b1_bias"][...], 0.)
    if geometric:
        np.testing.assert_array_equal(updates["b1_theta"][...], 0.)


@pytest.mark.gpu
@pytest.mark.parametrize("mode", MODES)
def test_lm_bea_fused(mode, monkeypatch):
    from scaffolds.transformer.attention.backends import fused_bea

    assert bea.check_fused(mode, precision="mixed")["checks"]
    terms = {}
    original = fused_bea._params

    def record_products(q, mechanism, precision, *, backward=False):
        assert mechanism == mode and precision == "mixed"
        params = original(q, mechanism, precision, backward=backward)
        terms[backward] = params["TERMS"]
        return params

    monkeypatch.setattr(fused_bea, "_params", record_products)
    _check_attention(mode, fused=True)
    assert terms == {False: 2, True: 1}


@pytest.mark.parametrize("mode", MODES)
def test_lm_model_requires_mixed_fused_attention(monkeypatch, mode):
    from flax import nnx
    from scaffolds.transformer import acceptance
    from scaffolds.transformer.attention.backends import selection
    from scaffolds.transformer.configs import config_to_dict
    from scaffolds.transformer.tests.test_b1_dispatch import _recipe

    cfg = _recipe(learned=False)
    cfg.model = replace(cfg.model, attention_b1=mode, attention_b1_cutoff=None,
                        qk_norm_head_scale_initial=.25)
    validate_config(cfg)
    monkeypatch.setattr(selection, "_runtime_platform", lambda: "cuda")
    monkeypatch.setattr(selection, "_cuda_compute_capabilities", lambda: ("10.0", "10.3"))
    assert selection.resolve_config_backend(cfg) == "fused"
    spec = acceptance.attention_spec(cfg, entry_module=__name__)
    paths = acceptance.test_paths(spec, config_to_dict(cfg), resolved_backend="fused", cpu=False)
    assert "scaffolds/transformer/tests/test_lm_bea.py" in paths
    assert not any("exp-0-fused" in path for path in paths)
    calls = []

    def check(q, k, v, valid, mechanism, coefficients, theta, *, precision, require_fused):
        assert mechanism == mode and require_fused and precision == "mixed"
        assert q.shape == k.shape == v.shape == (1, 2048, 2, 64)
        assert q.dtype == k.dtype == v.dtype == jnp.bfloat16
        assert (theta is not None) == mode.endswith("_geom")
        assert coefficients.dtype == jnp.float32
        calls.append((coefficients, valid))
        return jnp.zeros_like(v)

    monkeypatch.setattr(bea, "attend", check)
    state = create_state(cfg, jax.random.key(42))
    nnx.merge(state.graphdef, state.params)(jnp.zeros((1, 2048), dtype=jnp.int32))
    (coefficients, valid), = calls
    assert np.all(valid)
    np.testing.assert_array_equal(coefficients, np.broadcast_to([1., 0.], (1, 2048, 2, 2)))
