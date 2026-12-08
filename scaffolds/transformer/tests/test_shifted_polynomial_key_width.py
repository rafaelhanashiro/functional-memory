"""The row-power shifted kernel at Q/K widths 64, the reference shape's width, and 8. Its tiles were tuned and
qualified at Q/K width 4 (test_shifted_polynomial_attention.py); these cases run the same programs at value width 64:
the kernel against FP64 with signed tanh coefficients, at width 64 on the raw score at degrees 8 and 16, on
z = softplus(s) at degree 8 under the exp prefactor (e^s h_t(z) with a degree-eight core) and on z = e^s at degree
eight, alone and times softplus(s), and at width 8 on z = softplus(s) at degree seventeen (z h_t(z) with a
degree-sixteen core); the fused pure tanh and tanh query models at width 64, the fused e^s h_t(z) model at width 64
without QK normalization, the fused sum-of-squares z h_t(z) model at width 8 and the exp-input sum-of-squares models
at width 64 against the blocked reference's; and on CPU the shifted blocked e^s h_t(z) model at width 64 against the
unshifted one. Without QK normalization nothing bounds the scores, so at width 64 e^s h_t(z) also meets FP64 at row
maxima of 100 and 300, where e^s overflows FP32, and stays finite at score scales to 2,000."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.transformer.attention.output_scaling import max_abs_head_rms
from scaffolds.transformer.attention.shifted_polynomial import shifted_polynomial_attention
from scaffolds.transformer.tests.test_shifted_polynomial_attention import (
    LOGIT_ATOL, _assert_models_agree, _oracle, _pure_tanh_config, _source_config, exp_input_floors,
)
from scaffolds.transformer.tests.test_softplus_sos import _config

WIDTH = 64
DEGREES = (8, 16)


def _inputs(time, degree, width=WIDTH):
    """Scores with standard deviation 6 (up to about 20), as QK RMSNorm's learned scale reaches, and coefficients
    tanh(g + atanh(1/2))/r! of either sign, as pure tanh coefficients take."""
    rng = np.random.default_rng(640 + degree)
    q = 6 * rng.normal(size=(1, time, 2, width)).astype(np.float32)
    k = rng.normal(size=(1, time, 2, width)).astype(np.float32)
    v = rng.normal(size=(1, time, 2, 64)).astype(np.float32)
    g = rng.normal(size=(1, time, 2, degree + 1))
    c = (np.tanh(g + math.atanh(0.5)) / np.array([math.factorial(r) for r in range(degree + 1)])).astype(np.float32)
    cot = rng.normal(size=v.shape).astype(np.float32)
    return (q, k, v, c), cot


def _stress_inputs(time, degree):
    """Rows whose largest scores are 100 and 300, where e^s overflows FP32 (past 88.7) and the unshifted Mosaic
    e^s h_t(z) turned rows nonfinite (above about 65), each such key followed by one 0.5 lower, so that every later
    row weighs two keys within e^0.5 of each other (the row at each such key, whose causal mask hides the next, weighs
    it alone); a far negative key every row sees, whose e^s and softplus(s) underflow; and a last key, at 300.5, only
    the last row sees, so that row weighs three. Every query is sqrt(64) e_0, so each score is its key's first entry,
    exact in FP32: near 300 FP32 holds the key bound s + M log s to 3e-5, within the comparison. A sum of squares'
    coefficients, positive with signed lower orders."""
    rng = np.random.default_rng(6400 + degree)
    q = np.zeros((1, time, 2, WIDTH), np.float32)
    q[..., 0] = math.sqrt(WIDTH)
    k = rng.normal(size=q.shape).astype(np.float32)
    v = rng.normal(size=(1, time, 2, 64)).astype(np.float32)
    for position, score in ((0, -1000.), (time // 2, 100.), (time // 2 + 1, 99.5), (3 * time // 4, 300.),
                            (3 * time // 4 + 1, 299.5), (time - 1, 300.5)):
        k[0, position] = 0.0
        k[0, position, :, 0] = score
    c = (rng.uniform(0.1, 0.9, size=(1, time, 2, degree + 1))
         / np.array([math.factorial(r) for r in range(degree + 1)])).astype(np.float32)
    c[..., 1:degree:2] *= -0.1
    cot = rng.normal(size=v.shape).astype(np.float32)
    return (q, k, v, c), cot


@pytest.mark.parametrize("width,transform,prefactor,degree,stress", [
    *((WIDTH, "identity", "none", degree, False) for degree in DEGREES),
    # e^s h_t(z) with a degree-eight core at Q/K width 64: e^s times a polynomial of degree eight in z = softplus(s),
    # at the scores above and at the stress rows' row maxima of 100 and 300.
    (WIDTH, "softplus", "exp", 8, False),
    (WIDTH, "softplus", "exp", 8, True),
    # z h_t(z) with a degree-sixteen core at Q/K width 8: a polynomial of degree seventeen in z = softplus(s).
    (8, "softplus", "none", 17, False),
    # h_t(e^s) and softplus(s) h_t(e^s) with a degree-eight core: e^(8 s) overflows FP32 above s = 11.
    (WIDTH, "exp", "none", 8, False),
    (WIDTH, "exp", "softplus", 8, False),
])
@pytest.mark.parametrize("backend", ["blocked", pytest.param("fused", marks=pytest.mark.gpu)])
def test_shifted_composition_and_all_gradients_across_widths(backend, width, transform, prefactor, degree, stress):
    # 257 tokens: five query tiles of 64 and nine key tiles of 32, the last masked.
    if backend == "fused" and jax.default_backend() != "gpu":
        pytest.skip("The fused Triton program requires a GPU")
    args, cot = _stress_inputs(257, degree) if stress else _inputs(257, degree, width)
    with jax.enable_x64(True):
        oracle, pull = jax.vjp(lambda *a: _oracle(*a, transform, prefactor),
                               *(jnp.asarray(x, jnp.float64) for x in args))
        oracle_grads = pull(jnp.asarray(cot, jnp.float64))

    def normalized(*args):
        result, shift = shifted_polynomial_attention(*args, transform=transform, prefactor=prefactor, backend=backend)
        return max_abs_head_rms(result, 1e-6, shift[..., None])

    y, pull = jax.vjp(jax.jit(normalized), *map(jnp.asarray, args))
    grads = pull(jnp.asarray(cot))
    # At scores to about 20, a degree-16 row whose signed terms cancel resolves in FP32 (the fused kernel's TF32x3
    # products) to about 1e-5 of the output's largest entry (H200, 2026-11-23): bound the error by 1e-4 of it.
    np.testing.assert_allclose(y, oracle, rtol=2e-4, atol=1e-4 * float(jnp.max(jnp.abs(oracle))))
    # On z = e^s the largest order of a row's largest key dominates rows at these scores (orders differ by e^s), and
    # its coefficient's gradient nearly cancels under head RMSNorm: there the bound is at least four times the dense
    # FP32 evaluation's own error. Where one to three keys dominate a stress row, head RMSNorm leaves their
    # coefficients' gradients near-cancellations of terms of the gradient's largest scale; the bound keeps width 4's,
    # where FP32 resolves them only to about 1e-3 of it (the fused kernel's largest error at these rows was 3.9e-5 of
    # it, H100, 2026-12-07).
    floors = exp_input_floors(args, cot, oracle_grads, transform, prefactor)
    for name, actual, expected, floor in zip("qkvc", grads, oracle_grads, floors, strict=True):
        scale = float(jnp.max(jnp.abs(expected)))
        np.testing.assert_allclose(actual, expected, rtol=2e-3,
                                   atol=max((2e-3 if stress else 1e-4) * max(1.0, scale), floor), err_msg=name)


@pytest.mark.parametrize("scale", [100.0, 1000.0, 2000.0])
@pytest.mark.parametrize("backend", ["blocked", pytest.param("fused", marks=pytest.mark.gpu)])
def test_exp_prefactor_sos_stays_finite_at_unbounded_scores(backend, scale):
    """Without QK normalization nothing bounds a score (the plain-score runs' validation diagnostics recorded scores
    to 1,318.9): e^s h_t(z) at degree eight keeps every output and gradient finite at score standard deviations to
    2,000, with BF16 Q/K/V as the runs train, though e^s and its product with z^8 overflow FP32 long before (z^8 alone
    only past z = 65,536)."""
    if backend == "fused" and jax.default_backend() != "gpu":
        pytest.skip("The fused Triton program requires a GPU")
    rng = np.random.default_rng(int(scale))
    rows = (1, 257, 2)
    q, k, v = (jnp.asarray(factor * rng.normal(size=(*rows, WIDTH)), jnp.bfloat16) for factor in (scale, 1.0, 1.0))
    c = (rng.uniform(0.1, 0.9, size=(*rows, 9)) / np.array([math.factorial(r) for r in range(9)])).astype(np.float32)
    cot = jnp.asarray(rng.normal(size=(*rows, WIDTH)), jnp.float32)

    def loss(q, k, v, c):
        result, shift = shifted_polynomial_attention(q, k, v, c, transform="softplus", prefactor="exp",
                                                     backend=backend)
        return jnp.sum(max_abs_head_rms(result, 1e-6, shift[..., None]).astype(jnp.float32) * cot), shift

    (value, shift), grads = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True))(
        q, k, v, jnp.asarray(c))
    assert bool(jnp.isfinite(value)) and float(jnp.max(shift)) > 88.7
    for name, grad in zip("qkvc", grads, strict=True):
        assert bool(jnp.all(jnp.isfinite(grad.astype(jnp.float32)))), name


@pytest.mark.gpu
@pytest.mark.parametrize("degree", DEGREES)
def test_fused_pure_tanh_models_match_the_blocked_shifted_models_at_width_64(degree):
    assert jax.default_backend() == "gpu"
    blocked, fused = (_pure_tanh_config("none", attention_backend=backend, attention_polynomial_shift="row_power",
                                        attention_degree=degree, qk_head_dim=WIDTH, value_head_dim=WIDTH)
                      for backend in ("blocked", "fused"))
    _assert_models_agree(fused, blocked, rtol=2e-4, grad_rtol=2e-3, grad_atol=1e-3, logit_atol=LOGIT_ATOL)


@pytest.mark.gpu
def test_fused_tanh_query_model_matches_the_blocked_shifted_model_at_width_64():
    """The degree-sixteen tanh query polynomial (b + a tanh), the pure tanh runs' affine counterpart."""
    assert jax.default_backend() == "gpu"
    blocked, fused = (_source_config("query", attention_backend=backend, attention_polynomial_shift="row_power",
                                     qk_head_dim=WIDTH, value_head_dim=WIDTH)
                      for backend in ("blocked", "fused"))
    _assert_models_agree(fused, blocked, rtol=2e-4, grad_rtol=2e-3, grad_atol=1e-3, logit_atol=LOGIT_ATOL)


@pytest.mark.parametrize("backend", ["blocked", pytest.param("fused", marks=pytest.mark.gpu)])
def test_exp_prefactor_sos_model_without_qk_norm_at_width_64(backend):
    """e^s h_t(z), z = softplus(s), with a degree-eight query SoS core at Q/K and value width 64 and plain scores (no
    QK normalization), as the plain-score row-power runs train it: on CPU the shifted blocked model equals the
    unshifted one, logits and every parameter gradient (head RMSNorm divides the row factor out); on GPU the fused
    model equals the blocked shifted one."""
    options = dict(core_degree=8, qk_head_dim=WIDTH, value_head_dim=WIDTH, attention_head_rms_prescale="max_abs",
                   attention_score_prefactor="exp", qk_norm=False, qk_norm_head_scale=False)
    expected = _config(0, **options, **({"attention_polynomial_shift": "row_power"} if backend == "fused" else {}))
    actual = _config(0, **options, attention_polynomial_shift="row_power", attention_backend=backend)
    _assert_models_agree(actual, expected, rtol=2e-4, grad_rtol=2e-3, grad_atol=1e-3, logit_atol=LOGIT_ATOL)


@pytest.mark.gpu
def test_fused_sos_model_matches_the_blocked_shifted_model_at_width_8():
    """z h_t(z) with a degree-sixteen sum-of-squares core at Q/K width 8 and value width 64, as its runs train it."""
    assert jax.default_backend() == "gpu"
    blocked, fused = (_config(1, core_degree=16, attention_head_rms_prescale="max_abs", attention_backend=backend,
                              attention_polynomial_shift="row_power", value_head_dim=64)
                      for backend in ("blocked", "fused"))
    _assert_models_agree(fused, blocked, rtol=2e-4, grad_rtol=2e-3, grad_atol=1e-3, logit_atol=LOGIT_ATOL)


@pytest.mark.gpu
@pytest.mark.parametrize("prefactor", ("none", "softplus"))
def test_fused_exp_input_sos_models_match_the_blocked_shifted_models_at_width_64(prefactor):
    """h_t(e^s) and softplus(s) h_t(e^s) from the square start, degree-eight core, as the exp-input runs train them."""
    from scaffolds.transformer.tests.test_exp_input_sos import _exp_config

    assert jax.default_backend() == "gpu"
    blocked, fused = (_exp_config(prefactor, attention_backend=backend, qk_head_dim=WIDTH, value_head_dim=WIDTH)
                      for backend in ("blocked", "fused"))
    _assert_models_agree(fused, blocked, rtol=2e-4, grad_rtol=2e-3, grad_atol=1e-3, logit_atol=LOGIT_ATOL)
