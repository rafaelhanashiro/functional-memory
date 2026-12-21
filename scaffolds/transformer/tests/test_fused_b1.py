"""Full B1 forward and VJP checks against dense FP64, including the moving cutoff."""
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def _dense(q, k, v, coefficients, radius):
    """One causal matrix per head, with JAX's max subgradient shared across ties."""
    scores = jnp.einsum("bthd,bshd->bths", q, k) / math.sqrt(q.shape[-1])
    times = jnp.arange(q.shape[1])
    visible = times[None, :, None, None] >= times[None, None, None, :]
    gap = jnp.where(visible, scores, -jnp.inf).max(-1, keepdims=True) - scores
    radius = radius[None, None, :, None]
    u = jnp.where(visible & (gap < radius), (radius - gap) / radius, 0.)
    weights = sum(coefficients[..., i:i+1] * u**p / jnp.sqrt((u**(2*p)).sum(-1, keepdims=True) + 1e-6)
                  for i, p in enumerate((8, 1)))
    return jnp.einsum("bths,bshd->bthd", weights, v)


def _vjp(attend, operands, cotangent):
    output, pullback = jax.vjp(attend, *operands)
    return output, *pullback(cotangent)


def _reference(operands, cotangent):
    cpu = jax.devices("cpu")[0]
    with jax.enable_x64(), jax.default_device(cpu):
        inputs = jax.tree.map(lambda x: jax.device_put(np.asarray(x, np.float64), cpu), (operands, cotangent))
        return jax.jit(partial(_vjp, _dense))(*inputs)


def _case(time, dtype, *, initial=False):
    rng = np.random.default_rng(165)
    shape = (2, time, 2, 64)
    # Dyadic Q/K make score comparisons exact even when the dot reduction order differs.
    q, k = (np.rint(rng.standard_normal(shape) * 32).clip(-96, 96) / 32 for _ in range(2))
    q[:, :, 1] *= 2
    v = rng.standard_normal(shape)
    coeff = rng.standard_normal((*shape[:-1], 2)).astype(np.float32)
    if initial:
        coeff[...] = (1., 0.)  # The broad branch must still receive a gradient.
    radius = jnp.array([3.825, 6.7], dtype=jnp.float32)
    operands = (jnp.asarray(q, dtype), jnp.asarray(k, dtype), jnp.asarray(v, dtype), jnp.asarray(coeff), radius)
    # Production dO comes through a BF16 cast. Also cover a general FP32 dO in the short case.
    cotangent = jnp.asarray(rng.standard_normal(shape), jnp.float32 if initial else jnp.bfloat16).astype(jnp.float32)
    return operands, cotangent


def _check(actual, reference, operands):
    """Check both coefficient channels and both radius derivatives separately."""
    names = ("output", "dq", "dk", "dv", "dcoefficients", "dradius")
    dtypes = (jnp.float32, *(x.dtype for x in operands))
    for name, got, want, dtype in zip(names, actual, reference, dtypes, strict=True):
        assert got.dtype == dtype, name
        got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
        assert got.shape == want.shape and np.isfinite(got).all(), name
        axes = tuple(range(got.ndim - 1)) if name in ("dcoefficients", "dradius") else (1, 3)
        error = np.sqrt(np.sum((got - want)**2, axis=axes) / np.sum(want**2, axis=axes))
        # Q/K/V adjoints end with a cast back to their input dtype.
        tolerance = 0.0022 if dtype == jnp.bfloat16 else 1e-4
        assert np.all(error < tolerance), (name, error)
        peak = np.max(np.abs(got - want), axis=axes) / np.max(np.abs(want), axis=axes)
        assert np.all(peak < 4 * tolerance), (name, peak)


def test_ieee_interpreter_against_fp64():
    pytest.importorskip("triton")
    from scaffolds.transformer.attention.backends import fused_b1, triton_port

    with jax.default_device(jax.devices("cpu")[0]):
        operands, cotangent = _case(128, jnp.float32)
        with triton_port.interpreter():
            result = jax.jit(partial(_vjp, fused_b1.attention))(operands, cotangent)
        _check(result, _reference(operands, cotangent), operands)


@pytest.fixture(scope="module")
def gpu_backend():
    if jax.default_backend() != "gpu":
        pytest.skip("Requires a GPU allocation")
    from scaffolds.transformer.attention.backends import fused_b1

    return fused_b1


@pytest.fixture(scope="module", params=[128, 2048])
def gpu_case(request, gpu_backend):
    # Reuse the CPU oracle across precision modes, especially at production length.
    operands, cotangent = _case(request.param, jnp.bfloat16, initial=request.param == 128)
    return operands, cotangent, _reference(operands, cotangent)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["ieee", "split"])
def test_fused_forward_and_all_gradients(gpu_backend, gpu_case, precision):
    operands, cotangent, reference = gpu_case
    attend = partial(gpu_backend.attention, precision=precision)
    result = jax.jit(partial(_vjp, attend))(operands, cotangent)
    _check(result, reference, operands)
    if operands[0].shape[1] == 2048:
        # The model casts the output before W_O, so dO is exactly representable in BF16.
        fast = partial(attend, bf16_cotangent=True)
        optimized = jax.jit(partial(_vjp, fast))(operands, cotangent)
        _check(optimized, reference, operands)
        np.testing.assert_array_equal(optimized[0], result[0])


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["ieee", "split"])
def test_tied_maximum_across_tiles_and_exact_cutoff(gpu_backend, precision):
    # At query 254, keys 0 and 128 tie at the maximum with identical values.
    # Key 1 is exactly on the cutoff. A still larger score at key 255 is masked.
    q = jnp.zeros((1, 256, 1, 64), jnp.bfloat16).at[..., 0].set(8)
    k = jnp.zeros_like(q).at[..., 0].set(-3)
    k = k.at[0, jnp.array([0, 1, 128, 129, 255]), 0, 0].set(jnp.array([2, -2, 2, 1, 16], q.dtype))
    v = jnp.full_like(q, 2).at[:, 129].set(3)
    a = jnp.broadcast_to(jnp.array([1., -0.5], jnp.float32), (1, 256, 1, 2))
    operands = (q, k, v, a, jnp.array([4.], jnp.float32))
    cotangent = jnp.zeros(q.shape, jnp.float32).at[0, 254, 0, 0].set(1)
    attend = partial(gpu_backend.attention, precision=precision)
    result = jax.jit(partial(_vjp, attend))(operands, cotangent)
    _check(result, _reference(operands, cotangent), operands)
    dk = np.asarray(result[2][0, :, 0, 0], np.float32)
    assert dk[0] == dk[128] != 0
    assert dk[1] == dk[255] == 0


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["ieee", "split"])
def test_nonfinite_only_poisons_visible_rows(gpu_backend, precision):
    q = jnp.ones((2, 128, 1, 64), jnp.bfloat16)
    k = q.at[0, 73, 0, 0].set(-jnp.inf)
    a = jnp.ones((2, 128, 1, 2), jnp.float32).at[1, 40, 0, 1].set(jnp.nan)
    attend = partial(gpu_backend.attention, precision=precision)
    out = jax.jit(attend)(q, k, q, a, jnp.array([6.], jnp.float32))
    # A visible -inf score must produce an explicit failure even outside the support.
    poisoned = np.zeros((2, 128), dtype=bool)
    poisoned[0, 73:] = True
    poisoned[1, 40] = True
    assert np.isnan(np.asarray(out)[poisoned]).all()
    assert np.isfinite(np.asarray(out)[~poisoned]).all()
