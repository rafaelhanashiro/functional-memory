"""FP32 fused B1 for short causal histories, including non-power-of-two heads."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.transformer.attention import b1
from scaffolds.transformer.tests.test_fused_b1 import _check, _reference, _vjp


def _forecast_case(time, width):
    rng = np.random.default_rng(736)
    shape = (2, time, 2, width)
    # Dyadic products keep the argmax and active set independent of the dot
    # reduction order. Use full precision for V, the two projections and dO.
    q, k = (np.rint(32 * rng.standard_normal(shape)) / 32 for _ in range(2))
    v = rng.standard_normal(shape)
    a = rng.standard_normal((*shape[:3], 2))
    a[0] = (1., 0.)
    return jax.tree.map(lambda x: jnp.asarray(x, jnp.float32),
                        ((q, k, v, a, np.array([4.1, 6.])), rng.standard_normal(shape)))


def _compare(attention, case):
    operands, cotangent = case
    fused = jax.jit(partial(_vjp, attention))
    actual = fused(operands, cotangent)
    # The two batch contributions to the shared radius can nearly cancel.
    # Check the full VJP against FP64 and each contribution against strips.
    _check(actual, _reference(operands, cotangent), operands)
    strips = jax.jit(partial(_vjp, partial(b1._strips, mode="full", strip_size=512)))
    for sample in range(len(cotangent)):
        tangent = jnp.zeros_like(cotangent).at[sample].set(cotangent[sample])
        results = (function(operands, tangent) for function in (fused, strips))

        def select(result):
            return (*[x[sample:sample + 1] for x in result[:-1]], result[-1])

        _check(*map(select, results), operands)
    return actual


@pytest.mark.parametrize("time,width", [(3, 32), (42, 96), (19, 384)])
def test_forecast_interpreter(time, width):
    pytest.importorskip("triton")
    from scaffolds.transformer.attention.backends import fused_b1, triton_port

    with jax.default_device(jax.devices("cpu")[0]), triton_port.interpreter():
        _compare(fused_b1.attention, _forecast_case(time, width))


@pytest.mark.gpu
@pytest.mark.parametrize("time,width", [
    (3, 32), (12, 64), (42, 32), (42, 64), (42, 96), (42, 128),
    (42, 192), (42, 256), (42, 384), (336, 64), (720, 64),
])
def test_forecast_fused_vjp(time, width):
    if jax.default_backend() != "gpu":
        pytest.skip("Requires a GPU allocation")
    from scaffolds.transformer.attention.backends import fused_b1

    _compare(fused_b1.attention, _forecast_case(time, width))


@pytest.mark.gpu
def test_forecast_tied_maximum_and_causality():
    if jax.default_backend() != "gpu":
        pytest.skip("Requires a GPU allocation")
    from scaffolds.transformer.attention.backends import fused_b1

    # Two identical maximal keys in separate tiles. The larger future key
    # must have zero gradient. Place the signal in the last real channel.
    q = jnp.zeros((1, 42, 1, 192), jnp.float32).at[..., -1].set(8)
    k = jnp.zeros_like(q).at[:, (0, 38), :, -1].set(3).at[:, 41, :, -1].set(20)
    v = jnp.ones_like(q).at[:, 39].set(2)
    a = jnp.broadcast_to(jnp.array([1., -0.5], jnp.float32), (1, 42, 1, 2))
    cotangent = jnp.zeros_like(q).at[:, 40, :, -1].set(1.)
    operands = (q, k, v, a, jnp.array([4.], jnp.float32))
    result = _compare(fused_b1.attention, (operands, cotangent))
    dk = np.asarray(result[2][0, :, 0, -1])
    assert dk[0] == dk[38] != 0
    for gradient in result[1:5]:
        np.testing.assert_array_equal(gradient[:, 41], 0.)
