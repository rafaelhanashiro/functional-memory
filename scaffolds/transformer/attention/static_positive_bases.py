"""Static simplex-constrained positive polynomial bases for unnormalized attention.

Both parameterizations store unconstrained FP32 logits ``alpha`` (shape ``[m+1]`` per head,
exempt from weight decay), map them to a simplex ``theta = softmax(alpha)``, and expand the
resulting strictly nonnegative polynomial into FP32 monomial coefficients so it runs directly on
the existing blocked and Mosaic polynomial attention kernels:

- ``positive_taylor_mixture`` (on ``z = softplus(s) >= 0``, typically with prefactor ``e^s``):
      p(z) = sum_{r=0}^m theta_r z^r / r!
  Initialized at ``alpha = 0`` (uniform ``theta_r = 1/(m+1)``), which reproduces ``T_m(z)``
  up to a positive scalar factor cancelled identically by per-head RMSNorm.

- ``bernstein_mixture`` (on unit cosine scores ``c in [-1, 1]`` via ``rms_norm_cosine``,
  mapped to ``u = (1 + c) / 2 in [0, 1]``):
      p(u) = sum_{r=0}^m theta_r C(m, r) u^r (1 - u)^{m - r} = sum_{k=0}^m c_k(theta) c^k
  Initialized at ``alpha_r = 2 r / m`` (``theta_r proportional to exp(2 r / m)``), giving
  ``p((1 + c) / 2) proportional to (1 + (exp(2/m) - 1)(1 + c)/2)^m``, a strictly positive
  monotone polynomial closely matching ``exp(c)`` on ``[-1, 1]``.
"""

from __future__ import annotations

from functools import lru_cache
import math

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

POSITIVE_TAYLOR_MIXTURE = "positive_taylor_mixture"
BERNSTEIN_MIXTURE = "bernstein_mixture"
POSITIVE_STATIC_PARAMETERIZATIONS = (POSITIVE_TAYLOR_MIXTURE, BERNSTEIN_MIXTURE)


def _validate_degree(degree: int) -> int:
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 1:
        raise ValueError(f"Positive static polynomial bases require integer degree >= 1, got {degree!r}")
    return degree


def _validate_parameterization(parameterization: str) -> str:
    if parameterization not in POSITIVE_STATIC_PARAMETERIZATIONS:
        raise ValueError(f"Unknown positive static polynomial parameterization: {parameterization!r}")
    return parameterization


@lru_cache(maxsize=32)
def bernstein_to_monomial_matrix(degree: int) -> np.ndarray:
    """FP64 matrix B[r, k]: coefficient of c^k in C(m, r) ((1 + c)/2)^r ((1 - c)/2)^(m - r)."""
    degree = _validate_degree(degree)
    matrix = np.zeros((degree + 1, degree + 1), dtype=np.float64)
    scale = 0.5 ** degree
    for r in range(degree + 1):
        poly = np.array([1.0], dtype=np.float64)
        for _ in range(r):
            poly = np.convolve(poly, np.array([1.0, 1.0], dtype=np.float64))
        for _ in range(degree - r):
            poly = np.convolve(poly, np.array([1.0, -1.0], dtype=np.float64))
        matrix[r] = math.comb(degree, r) * scale * poly
    matrix.setflags(write=False)
    return matrix


def initial_logits(degree: int, parameterization: str) -> tuple[float, ...]:
    """Unconstrained FP32 logit initialization for each simplex-constrained static basis."""
    degree = _validate_degree(degree)
    parameterization = _validate_parameterization(parameterization)
    if parameterization == POSITIVE_TAYLOR_MIXTURE:
        return (0.0,) * (degree + 1)
    # Bernstein init: theta_r proportional to exp(2 r / m) -> (1 + (exp(2/m) - 1) u)^m ~ exp(1 + c).
    return tuple(2.0 * order / degree for order in range(degree + 1))


def parameter_specs(*, degree: int, sharing: str, parameterization: str):
    """Decay-exempt per-head (or shared) logits stored under ``polynomial_coefficients``."""
    from scaffolds.transformer.attention.parameters import AttentionParameterSpec

    return (
        AttentionParameterSpec(
            name="polynomial_coefficients",
            argument="polynomial_coefficients",
            initial=initial_logits(degree, parameterization),
            sharing=sharing,
            weight_decay=False,
        ),
    )


def simplex_weights(logits: jax.Array) -> jax.Array:
    """FP32 simplex weights theta = softmax(alpha) along the last axis."""
    return jax.nn.softmax(logits.astype(jnp.float32), axis=-1)


def effective_coefficients(logits: jax.Array, degree: int, *, parameterization: str) -> jax.Array:
    """Expand stored logits [..., m+1] into FP32 monomial coefficients [..., m+1]."""
    degree = _validate_degree(degree)
    parameterization = _validate_parameterization(parameterization)
    if logits.shape[-1] != degree + 1:
        raise ValueError(f"Expected {degree + 1} logits for degree {degree}, got shape {logits.shape}")
    weights = simplex_weights(logits)
    if parameterization == POSITIVE_TAYLOR_MIXTURE:
        inv_factorials = jnp.asarray([1.0 / math.factorial(order) for order in range(degree + 1)], jnp.float32)
        return weights * inv_factorials
    matrix = jnp.asarray(bernstein_to_monomial_matrix(degree), jnp.float32)
    return jnp.einsum("...r,rk->...k", weights, matrix, precision=lax.Precision.HIGHEST)


def effective_coefficients_numpy(logits, degree: int, *, parameterization: str) -> tuple[np.ndarray, np.ndarray]:
    """FP64 (simplex_weights, monomial_coefficients) for diagnostics."""
    degree = _validate_degree(degree)
    parameterization = _validate_parameterization(parameterization)
    raw = np.asarray(logits, dtype=np.float64)
    if raw.shape[-1] != degree + 1:
        raise ValueError(f"Expected {degree + 1} logits for degree {degree}, got shape {raw.shape}")
    shifted = raw - np.max(raw, axis=-1, keepdims=True)
    exp_raw = np.exp(shifted)
    weights = exp_raw / np.sum(exp_raw, axis=-1, keepdims=True)
    if parameterization == POSITIVE_TAYLOR_MIXTURE:
        inv_factorials = np.asarray([1.0 / math.factorial(order) for order in range(degree + 1)], dtype=np.float64)
        return weights, weights * inv_factorials
    matrix = bernstein_to_monomial_matrix(degree)
    return weights, np.einsum("...r,rk->...k", weights, matrix)
