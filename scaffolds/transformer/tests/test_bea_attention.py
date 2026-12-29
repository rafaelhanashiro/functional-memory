"""Numerical checks on the same masked causal rows for all BEA variants."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.transformer.attention import bea


def _case(mode, dtype=jnp.float32):
    rng = np.random.default_rng(42)
    shape = (2, 128, 2, 64)
    q, k = [jnp.array(np.rint(rng.standard_normal(shape) * 16) / divisor, dtype)
            for divisor in (64, 16)]
    # Exact tie across tiles. The third key is exactly on the support edge.
    q = q.at[0, 127, 0].set(0.).at[0, 127, 0, 0].set(8.)
    k = k.at[0, :, 0, 0].set(-1.).at[0, 22, 0, 0].set(0.)
    k = k.at[0, 90, 0, 0].set(0.).at[0, 88, 0, 0].set(-.5)
    v, g = [jnp.array(rng.standard_normal(shape), dtype) for _ in range(2)]
    valid = jnp.zeros(shape[:2], bool).at[0, 4:].set(True).at[0, 63:69].set(False)
    a = (jnp.array(rng.standard_normal((*shape[:3], 2)), jnp.float32)
         if mode in bea.TWO_BAND else None)
    theta = jnp.array([[.2, -.1], [.7, -.4]], jnp.float32) if mode.endswith("_geom") else None
    return (q, k, v, a, theta), valid, g


def _run(fn, mode, inputs, mask, cotangent):
    def apply(q, k, v, a, theta):
        return fn(q, k, v, mask, mode, a, theta)
    out, vjp = jax.vjp(apply, *inputs)
    return (out, *vjp(cotangent))


@pytest.mark.parametrize("mode", bea.MECHANISMS)
def test_fused_masked_forward_vjp(mode):
    pytest.importorskip("triton")
    pytest.importorskip("torch")
    from scaffolds.transformer.attention.backends import fused_bea, triton_port

    with jax.default_device(jax.devices("cpu")[0]), triton_port.interpreter():
        operands, mask, g = _case(mode)
        evaluate = jax.jit(_run, static_argnums=(0, 1))
        actual = evaluate(fused_bea.attention, mode, operands, mask, g)
        expected = evaluate(bea.attend_reference, mode, operands, mask, g)
        for x, y in zip(actual, expected, strict=True):
            if y is not None:
                assert jnp.isfinite(x).all()
                np.testing.assert_allclose(x, y, rtol=2e-4, atol=3e-5)
        for x in actual[:4]:
            np.testing.assert_array_equal(x[1], 0.)
        for x in actual[2:4]:
            np.testing.assert_array_equal(x[~mask], 0.)


@pytest.mark.parametrize("mode", bea.MECHANISMS)
def test_dense_weights_and_padding(mode):
    # Identity V exposes the weights. Exclude the largest key and check that
    # an empty prefix never contributes to the max or any denominator.
    x = jnp.array([8., .25, .5, -.5, 1.2, 0.])
    q = jnp.ones((1, 6, 1, 6), jnp.float32) / np.sqrt(6.)
    k = jnp.broadcast_to(x[None, :, None, None], q.shape)
    v = jnp.eye(6)[None, :, None, :]
    mask = jnp.array([[False, True, True, True, False, True]])
    a = jnp.broadcast_to(jnp.array([2., -1.]), (1, 6, 1, 2)) if mode in bea.TWO_BAND else None
    theta = jnp.zeros((1, 2)) if mode.endswith("_geom") else None
    out = bea.attend(q, k, v, mask, mode, a, theta)[0, :, 0, :]
    expected = np.zeros((6, 6))
    for t in range(1, 6):
        keep = np.asarray(mask[0]) & (np.arange(6) <= t)
        gap = np.asarray(x)[keep]
        gap -= gap.max()
        u = np.maximum(1. + gap, 0.) if mode.startswith("tpa") else np.exp(gap)

        def normalize(z):
            l1, l2 = np.sum(z), np.linalg.norm(z)
            norm = {"tpa_l2": l2, "exp_l2": l2, "tpa_geom": np.sqrt(l1 * l2),
                    "exp_geom": np.sqrt(l1 * l2), "exp_hrms": 1.}.get(mode, l1)
            return z / norm
        expected[t, keep] = (2. * normalize(u**8) - normalize(u)) if a is not None else normalize(u)
    np.testing.assert_allclose(out, expected, atol=2e-6)
    np.testing.assert_array_equal(out[0], 0.)


def test_fused_required_rejects_reference():
    x = jnp.ones((1, 4, 1, 64))
    with pytest.raises(RuntimeError, match="Fused BEA required"):
        bea.attend(x, x, x, jnp.ones((1, 4), bool), "softmax", require_fused=True)
    with pytest.raises(RuntimeError, match="Fused BEA required"):
        bea.attend(x, x, x, jnp.ones((1, 4), bool), "softmax", precision="mixed")


@pytest.mark.gpu
@pytest.mark.parametrize("mode", bea.MECHANISMS)
@pytest.mark.parametrize("precision", ["split", "mixed"])
def test_gpu_masked_bf16(mode, precision):
    if jax.default_backend() != "gpu":
        pytest.skip("Needs a CUDA allocation")
    assert bea.check_fused(mode, precision=precision)["checks"]
