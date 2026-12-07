"""Blocked causal reference evaluation shared by attention mechanisms.

Two plain-JAX executions of one per-block arithmetic (``_attend_block``):

- ``blocked_dot_product_attention``, the historical scan of 128-query blocks against
  every key. Diagnostics, kernel qualification, and every run that recorded the scan use it.
- ``strip_dot_product_attention``, causal 512-query strips against their key prefixes,
  for training with ``model.attention_blocked_implementation: strips``.

``blocked_backend_attention`` selects between them for the mechanisms.
"""

from functools import partial
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from scaffolds.transformer.attention.taylor import _taylor_polynomial, _validate_degree
from scaffolds.transformer.attention.learned_quadratic import _quadratic_polynomial
from scaffolds.transformer.attention.nonnegative_polynomial import square_sum_polynomial, validate_factors
from scaffolds.transformer.attention.rational_polynomial import denominator_factors, select_denominator
from scaffolds.transformer.attention.spline import (
    basis_count, evaluate as evaluate_spline, score_coverage, to_pieces, validate_knots,
)
from scaffolds.transformer.attention.score_bias import HISTOGRAM_EDGES, NEAR_ZERO, operand_kind
from scaffolds.transformer.attention.score_transform import apply as transform_scores, validate as validate_transform
from scaffolds.transformer.attention.score_transform import prefactor as prefactor_values, validate_prefactor
from scaffolds.transformer.attention.score_mlp import FORMS as SCORE_MLP_FORMS, score_kernel
from scaffolds.transformer.attention.unnormalized import _learned_polynomial

QUERY_BLOCK_SIZE = 128
STRIP_SIZE = 512
BLOCKED_IMPLEMENTATIONS = ("scan", "strips")
# Per-head diagnostic arrays: the scan reduces them over its blocks alone.
PER_HEAD_DIAGNOSTICS = ("forget_gate_", "spline_", "score_bias_", "score_transform_")


class _Spline(NamedTuple):
    """A B-spline kernel (attention/spline.py): its basis, and static coefficients' pieces."""

    knots: tuple[float, ...]
    degree: int
    # Static coefficients' local piece polynomials [heads, pieces, degree + 1] in the compute
    # dtype; query coefficients are converted by each execution, beside its other query operands.
    pieces: jax.Array | None
    query: bool


class _Mechanism(NamedTuple):
    """One call's validated kernel settings and parameter arrays, shared by all of its blocks."""

    attention_degree: int | None
    attention_normalization: bool
    quadratic_mode: str
    coefficients: jax.Array | None
    polynomial_coefficients: jax.Array | None
    polynomial_square_factors: jax.Array | None
    denominator_factor_arrays: tuple[jax.Array, ...] | None
    query_conditioned: bool
    key_conditioned: bool
    nonnegative: bool
    rational: bool
    signed: bool
    extended_diagnostics: bool
    endpoint: bool
    decayed: bool
    per_order: bool
    query_decay_mode: str
    spline: _Spline | None
    # Per-degree score biases of query coefficients: "row" (beta_r(t)), "pair" (b_r + a_r tanh(p_tr + q_ir)).
    score_bias: str | None = None
    # The kernel's input z = phi(s) (attention/score_transform.py); "identity" is s itself.
    score_transform: str = "identity"
    # The prefactor f(s) multiplying every kernel value (attention/pieces.py); "none" multiplies nothing.
    score_prefactor: str = "none"
    negative_score_branch: str = "none"
    score_mlp: bool = False
    score_mlp_form: str = "kernel"
    score_mlp_slope: jax.Array | None = None
    score_mlp_output_bias: jax.Array | None = None
    # "row_max" evaluates the unnormalized exponential as e^(logit - m_t) and returns m_t beside the output
    # (attention/output_scaling.py); "none" is e^logit, as every historical call.
    exp_shift: str = "none"


def _mechanism(q, k, v, compute, block_size, block_name, *, attention_degree, attention_normalization,
               coefficients, quadratic_mode, polynomial_coefficients, polynomial_square_factors,
               query_polynomial_coefficients, key_polynomial_factors, query_log_decay, query_decay_mode,
               query_gate_input, key_gate_input, gate_log_rate, spline_knots=None, spline_coefficients=None,
               query_spline_coefficients=None, score_bias_row_shift=None, score_bias_query_input=None,
               score_bias_key_input=None, score_bias_offset=None, score_bias_amplitude=None,
               score_transform="identity", score_prefactor="none", negative_score_branch="none", score_mlp_amplitude=None, score_mlp_offset=None,
               score_mlp_slope=None, score_mlp_form="kernel", score_mlp_output_bias=None, exp_shift="none",
               **denominators) -> _Mechanism:
    """Validate one call's arguments (shared by the scan and the strips) and derive its settings."""
    _validate_degree(attention_degree)
    if not isinstance(attention_normalization, bool):
        raise ValueError("attention_normalization must be a boolean")
    spline = None
    if spline_knots is not None or spline_coefficients is not None or query_spline_coefficients is not None:
        if spline_knots is None or (spline_coefficients is None) == (query_spline_coefficients is None):
            raise ValueError("A B-spline kernel requires its knots and exactly one of static or query coefficients")
        if (attention_normalization or quadratic_mode != "fixed" or coefficients is not None
                or polynomial_coefficients is not None or polynomial_square_factors is not None
                or query_polynomial_coefficients is not None or key_polynomial_factors is not None
                or query_log_decay is not None or query_decay_mode != "cumulative"
                or any(value is not None for value in (query_gate_input, key_gate_input, gate_log_rate))
                or any(value is not None for value in denominators.values())):
            raise ValueError("B-spline coefficients define an unnormalized kernel alone, without decay")
        spline = _Spline(validate_knots(spline_knots, attention_degree), attention_degree, None,
                         query_spline_coefficients is not None)
    if not attention_normalization and quadratic_mode != "fixed":
        raise ValueError("Unnormalized attention requires the exponential or a fixed Taylor kernel")
    if quadratic_mode not in ("fixed", "positive", "unrestricted"):
        raise ValueError(f"Unknown quadratic mode: {quadratic_mode}")
    if quadratic_mode != "fixed" and (attention_degree != 2 or coefficients is None):
        raise ValueError("Learned quadratic attention requires degree=2 and coefficients")
    if quadratic_mode == "fixed" and coefficients is not None:
        raise ValueError("Fixed attention does not accept learned coefficients")
    if polynomial_coefficients is not None:
        if quadratic_mode != "fixed":
            raise ValueError("Learned polynomial coefficients exclude the learned quadratic modes")
        if attention_degree is None or attention_degree < 1:
            raise ValueError("Learned polynomial coefficients require an integer attention_degree >= 1")
    query_conditioned = query_polynomial_coefficients is not None
    if query_conditioned and (attention_normalization or attention_degree is None or attention_degree < 1
                              or polynomial_coefficients is not None or coefficients is not None
                              or polynomial_square_factors is not None or denominators):
        raise ValueError("Query coefficients define an unnormalized polynomial of degree >= 1 alone")
    score_mlp_arrays = (score_mlp_amplitude, score_mlp_offset, score_mlp_slope)
    score_mlp = any(array is not None for array in score_mlp_arrays)
    if score_mlp:
        if any(array is None for array in score_mlp_arrays):
            raise ValueError("A score MLP requires its unit amplitudes, offsets, and slopes")
        if (attention_normalization or attention_degree is not None or quadratic_mode != "fixed"
                or coefficients is not None or polynomial_coefficients is not None
                or polynomial_square_factors is not None or query_conditioned or denominators
                or spline is not None):
            raise ValueError("A score MLP defines an unnormalized kernel alone, without a degree or coefficients")
        if score_mlp_form not in SCORE_MLP_FORMS:
            raise ValueError(f"Unknown score-MLP form: {score_mlp_form}")
        if query_decay_mode != "cumulative":
            raise ValueError("A score MLP supports only the cumulative forget-gate decay")
    if score_mlp_output_bias is not None and (
            not score_mlp or score_mlp_form != "kernel" or query_log_decay is not None):
        raise ValueError("A score-MLP output bias requires the kernel form without a forget gate")
    nonnegative = polynomial_square_factors is not None
    if nonnegative:
        if polynomial_coefficients is not None or quadratic_mode != "fixed" or not attention_normalization:
            raise ValueError("Square factors define the kernel alone, under row normalization")
        validate_factors(polynomial_square_factors, attention_degree, q.shape[2])
    selected = select_denominator(q.shape[2], **denominators)
    rational = selected is not None
    denominator_factor_arrays = None
    if rational:
        if polynomial_coefficients is None or not attention_normalization:
            raise ValueError("Denominator coefficients require learned numerator coefficients and row normalization")
        denominator_factor_arrays = denominator_factors(selected[0], selected[1], selected[2], dtype=compute)
    signed = score_mlp or query_conditioned or polynomial_coefficients is not None or quadratic_mode == "unrestricted" or (
        not nonnegative and quadratic_mode == "fixed"
        and attention_degree is not None and attention_degree % 2 == 1
    ) or spline is not None
    extended_diagnostics = quadratic_mode != "fixed" or signed or nonnegative
    if not isinstance(block_size, int) or isinstance(block_size, bool) or block_size <= 0:
        raise ValueError(f"{block_name} must be a positive integer")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Q, K, V must have shape [batch, time, heads, channels]")
    if q.shape != k.shape or q.shape[:3] != v.shape[:3]:
        raise ValueError("Q/K shapes and Q/K/V batch, time, and head dimensions must match")
    batch, time, heads, qk_dim = q.shape
    if coefficients is not None and coefficients.shape not in ((2,), (heads, 2)):
        raise ValueError("Quadratic coefficients must have shape (2,) or (heads, 2)")
    if polynomial_coefficients is not None and polynomial_coefficients.shape not in (
            (attention_degree + 1,), (heads, attention_degree + 1)):
        raise ValueError("Polynomial coefficients must have shape (m+1,) or (heads, m+1)")
    from scaffolds.transformer.attention.split_score import DENOMINATORS
    extra = 4 if negative_score_branch in DENOMINATORS else 0
    if query_conditioned and query_polynomial_coefficients.shape != (batch, time, heads, attention_degree + 1 + extra):
        raise ValueError("Query coefficients must have shape [batch,time,heads,m+1]")
    key_conditioned = key_polynomial_factors is not None
    if key_conditioned and (not query_conditioned
                            or key_polynomial_factors.shape != query_polynomial_coefficients.shape):
        raise ValueError("Key factors require query coefficients of the same shape [batch,time,heads,m+1]")
    endpoint = any(value is not None for value in (query_gate_input, key_gate_input, gate_log_rate))
    per_order = ((query_log_decay is not None and query_log_decay.ndim == 4)
                 or (query_gate_input is not None and query_gate_input.ndim == 4))
    if per_order and not query_conditioned:
        raise ValueError("Per-order decay requires query-coefficient polynomial attention")
    gate_shape = (batch, time, heads, attention_degree + 1) if per_order else (batch, time, heads)
    rate_shape = (heads, attention_degree + 1, 1) if per_order else (heads, 1)
    if endpoint and (any(value is None for value in (query_gate_input, key_gate_input, gate_log_rate))
                     or query_log_decay is not None or query_decay_mode != "query_distance"):
        raise ValueError("Endpoint decay requires all three operands and query-distance mode without log decay")
    if endpoint and (query_gate_input.shape != gate_shape
                     or key_gate_input.shape != gate_shape or gate_log_rate.shape != rate_shape):
        raise ValueError("Endpoint inputs require [batch,time,heads] and log rate [heads,1]")
    decayed = query_log_decay is not None or endpoint
    if query_decay_mode not in ("cumulative", "query_distance"):
        raise ValueError(f"Unknown query decay mode: {query_decay_mode}")
    if query_decay_mode != "cumulative" and not decayed:
        raise ValueError("A query-distance decay mode requires query_log_decay")
    exponential = attention_degree is None and quadratic_mode == "fixed"
    # Endpoint operands, like a log decay, apply to query coefficients alone, softmax, or the
    # unnormalized exponential; only query coefficients take per-order gates (above).
    if decayed and (not (query_conditioned or exponential)
                    or (not endpoint and query_log_decay.shape != gate_shape)):
        raise ValueError("A forget gate's log decay [batch,time,heads] requires query coefficients alone, "
                         "softmax, or the unnormalized exponential")
    if query_decay_mode != "cumulative" and not (query_conditioned or exponential):
        raise ValueError("The query-distance decay mode requires query coefficients, softmax, or the "
                         "unnormalized exponential")
    score_bias = None
    bias_operands = dict(row_shift=score_bias_row_shift, query_input=score_bias_query_input,
                         key_input=score_bias_key_input, offset=score_bias_offset, amplitude=score_bias_amplitude)
    if any(value is not None for value in bias_operands.values()):
        if not query_conditioned:
            # Any decay and key factors compose: each order's term c_r G_r (z + beta_r)^r takes its key factor and
            # per-order decay, and a shared decay multiplies the sum.
            raise ValueError("Per-degree score biases apply to query-coefficient polynomial attention alone")
        score_bias = operand_kind(query_polynomial_coefficients.shape, **bias_operands)
    validate_prefactor(score_prefactor)
    # The exponential (softmax or unnormalized) reads phi(s) under any decay; polynomials, as qualified so far,
    # take a transform with query coefficients alone (static ones arrive broadcast per query).
    exponential_kernel = (exponential and not score_mlp and spline is None and polynomial_coefficients is None
                          and polynomial_square_factors is None and not query_conditioned and not rational)
    if validate_transform(score_transform) != "identity" and not exponential_kernel and not query_conditioned:
        # Composition (attention/pieces.py): the per-query polynomial reads z = phi(s) under any key factors, decay
        # and score biases; static and fixed coefficients arrive here broadcast per query.
        raise ValueError("A score transform applies to the exponential or query-coefficient polynomial attention")
    if score_transform == "exp":
        # Its powers e^(r s) overflow FP32 above s = 88.7 / r, and exp of it is no kernel: only the row-power shifted
        # polynomial (attention/shifted_polynomial.py) evaluates it, in units of its row's largest power.
        raise ValueError("The exp score transform runs only in the row-power shifted polynomial, not on the "
                         "blocked backend's direct evaluation")
    from scaffolds.transformer.attention.pieces import EXP_SHIFTS

    if exp_shift not in EXP_SHIFTS:
        raise ValueError(f"Unknown exponential shift: {exp_shift!r}")
    if exp_shift != "none" and (attention_normalization or not exponential_kernel):
        raise ValueError("The row-maximum shift applies to the unnormalized exponential alone")
    if score_mlp:
        width = score_mlp_slope.shape[-1] if score_mlp_slope.ndim == 2 else 0
        if (width < 1 or score_mlp_slope.shape != (heads, width)
                or score_mlp_amplitude.shape != (batch, time, heads, width)
                or score_mlp_offset.shape != score_mlp_amplitude.shape):
            raise ValueError("A score MLP requires amplitudes and offsets [batch,time,heads,J] and slopes [heads,J]")
        if score_mlp_output_bias is not None and score_mlp_output_bias.shape != (heads, 1):
            raise ValueError("A score-MLP output bias must have shape [heads,1]")
    if min(batch, time, heads, qk_dim, v.shape[-1]) <= 0:
        raise ValueError("Attention dimensions must be positive")
    if spline is not None:
        count = basis_count(spline.knots, spline.degree)
        if spline.query and query_spline_coefficients.shape != (batch, time, heads, count):
            raise ValueError(f"Query B-spline coefficients must have shape [batch,time,heads,{count}]")
        if not spline.query:
            if spline_coefficients.shape not in ((count,), (heads, count)):
                raise ValueError(f"B-spline coefficients must have shape ({count},) or (heads, {count})")
            # The fixed linear map to local piece polynomials, once per call.
            spline = spline._replace(pieces=to_pieces(jnp.broadcast_to(spline_coefficients, (heads, count)),
                                                      spline.knots, spline.degree, compute))
    return _Mechanism(
        attention_degree=attention_degree, attention_normalization=attention_normalization,
        quadratic_mode=quadratic_mode, coefficients=coefficients, polynomial_coefficients=polynomial_coefficients,
        polynomial_square_factors=polynomial_square_factors, denominator_factor_arrays=denominator_factor_arrays,
        query_conditioned=query_conditioned, key_conditioned=key_conditioned, nonnegative=nonnegative,
        rational=rational, signed=signed, extended_diagnostics=extended_diagnostics, endpoint=endpoint,
        decayed=decayed, per_order=per_order, query_decay_mode=query_decay_mode, spline=spline,
        score_bias=score_bias, score_transform=score_transform, score_prefactor=score_prefactor, negative_score_branch=negative_score_branch, score_mlp=score_mlp,
        score_mlp_form=score_mlp_form,
        score_mlp_slope=None if score_mlp_slope is None else score_mlp_slope.astype(compute),
        score_mlp_output_bias=None if score_mlp_output_bias is None else score_mlp_output_bias.astype(compute),
        exp_shift=exp_shift,
    )


def _attend_block(mechanism, query, start, rows, *, block_size, time, key_positions, k, v, query_coefficients,
                  key_factors, query_gate_input, key_gate, gate_log_rate, gate_rate, query_log_decay,
                  key_log_decay, compute, output_dtype, return_diagnostics, spline_pieces=None,
                  score_bias_rows=None, score_bias_key=None, score_bias_head=None,
                  score_mlp_amplitude=None, score_mlp_offset=None):
    """The query block [start, start + block_size) against the keys at ``key_positions``.

    ``query`` holds the block's queries and ``rows(array)`` takes its rows of a query-side
    [batch, time, ...] array (query coefficients, a query B-spline's pieces [batch, time, heads,
    pieces, degree + 1], gate inputs, log decay, score-bias row shifts or query inputs [batch, time,
    heads, m]). ``k``, ``v`` and the per-key operands (key factors, key gate [batch, heads, 1, keys],
    key log decay, score-bias key inputs [batch, heads, 1, keys, m]) cover ``key_positions``: every key
    in the scan, the causal prefix in a strip. ``score_bias_head`` holds the pair shift's offset and
    amplitude [heads, m]. Arithmetic is in ``compute``, FP32 in every model; the output has
    ``output_dtype``, V's dtype.
    """
    m = mechanism
    batch, _, heads, qk_dim = query.shape
    query_positions = start + jnp.arange(block_size)
    causal = key_positions[None, :] <= query_positions[:, None]
    actual_rows = query_positions < time
    measured = causal & actual_rows[:, None]
    # Preserve BF16 input compute with FP32 dot-product accumulation.
    scores = jnp.einsum(
        "bqhd,bkhd->bhqk", query, k,
        preferred_element_type=compute,
    ) * (1.0 / math.sqrt(qk_dim))
    if m.decayed and not m.per_order:
        if m.endpoint:
            query_input = rows(query_gate_input)
            query_input = jnp.swapaxes(query_input, 1, 2)[..., None]
            valid_gate_inputs = (jnp.isfinite(query_input) & jnp.isfinite(key_gate)
                                 & jnp.isfinite(gate_log_rate[:, 0])[None, :, None, None])
            query_decay = -gate_rate * jax.nn.softplus(query_input + key_gate)
            query_decay = jnp.where(valid_gate_inputs, query_decay, jnp.nan)
        else:
            query_decay = rows(query_log_decay)
            query_decay = jnp.swapaxes(query_decay, 1, 2)[..., None]
        if m.query_decay_mode == "cumulative":
            # prod_(j=i+1..t) alpha_j = exp(L_t - L_i), never above one for causal pairs.
            gap = jnp.where(causal, query_decay - jnp.swapaxes(key_log_decay, 1, 2)[:, :, None, :], 0.0)
        else:
            # The current query chooses a single rate for its entire prefix. Never
            # exponentiate positive gaps for masked future keys; the diagonal is exp(0).
            distance = jnp.maximum(query_positions[:, None] - key_positions[None, :], 0)
            valid_decay = jnp.isfinite(query_decay) & (query_decay <= 0)
            safe_decay = jnp.where(valid_decay, query_decay, 0.0)
            gap = safe_decay * distance.astype(compute)
    # The exponential kernels see the decayed logits s_ti + L_t - L_i, or s_ti + (t - i) log alpha_t, or
    # with endpoint operands s_ti + (t - i) log alpha_ti, the pair rate computed above; with a transform,
    # phi(s_ti) in place of s_ti (evaluated at the masked entries' zero score, whose weights are zeroed below).
    exponent_scores = scores
    if m.attention_degree is None and not m.score_mlp and m.score_transform != "identity":
        exponent_scores = transform_scores(jnp.where(causal, scores, 0.0), m.score_transform)
    logits = exponent_scores + gap if m.decayed and m.attention_degree is None else exponent_scores
    # As for the polynomials, a nonfinite or positive raw log alpha_t poisons its query's row, and a
    # nonfinite endpoint input or log rate every causal pair it enters (and so those pairs' rows).
    poison_invalid_rate = m.decayed and m.attention_degree is None and m.query_decay_mode == "query_distance"
    if m.score_mlp:
        safe_scores = jnp.where(causal, scores, 0.0)
        amplitude, offset = (jnp.swapaxes(rows(array), 1, 2)
                             for array in (score_mlp_amplitude, score_mlp_offset))
        kernel = score_kernel(safe_scores, amplitude, offset, m.score_mlp_slope, m.score_mlp_form)
        if m.score_mlp_output_bias is not None:
            kernel = kernel + m.score_mlp_output_bias[None, :, None, :]
        if m.decayed:
            kernel = kernel * jnp.exp(gap)
        invalid_kernel = ~jnp.isfinite(kernel)
    elif not m.attention_normalization and m.attention_degree is None:
        # A row shift changes the unnormalized operator. Underflow to zero
        # is allowed; a nonfinite causal exponential poisons the output.
        if m.exp_shift == "row_max":
            # Unless head RMSNorm takes the shift with the output (attention/output_scaling.py), which keeps the
            # function: e^(logit - m_t), m_t the row's largest causal (decayed, transformed) logit, a constant to
            # differentiation. A row without a finite maximum shifts by zero, as its weights are all e^(-inf) = 0;
            # a NaN or infinite one poisons the row as unshifted.
            shift = jax.lax.stop_gradient(jnp.max(jnp.where(causal, logits, -jnp.inf), axis=-1, keepdims=True))
            shift = jnp.where(shift == -jnp.inf, 0.0, shift)
            kernel = jnp.exp(jnp.where(causal, logits - shift, 0.0))
        else:
            kernel = jnp.exp(jnp.where(causal, logits, 0.0))
        if poison_invalid_rate:
            kernel = jnp.where(valid_decay, kernel, jnp.nan)
        invalid_kernel = ~jnp.isfinite(kernel)
    elif m.attention_degree is None:
        # Shifting is an exact identity only for the exponential control. The row maximum
        # is over the decayed logits, so the shift stays exact under the decay.
        maximum = jnp.max(jnp.where(causal, logits, -jnp.inf), axis=-1, keepdims=True)
        safe_scores = jnp.where(causal, logits - maximum, 0.0)
        kernel = jnp.exp(safe_scores)
        if poison_invalid_rate:
            kernel = jnp.where(valid_decay, kernel, jnp.nan)
        invalid_kernel = (~jnp.isfinite(kernel)) | (kernel < 0)
    else:
        # Evaluate masked positions at zero, never at masking sentinels.
        safe_scores = jnp.where(causal, scores, 0.0)
        if m.spline is not None:
            if m.spline.query:
                block_pieces = rows(spline_pieces)

                def piece_coefficient(piece, order):
                    # [b, h, q, 1]: each query's own piece polynomials.
                    return jnp.swapaxes(block_pieces[..., piece, order], 1, 2)[..., None]
            else:
                def piece_coefficient(piece, order):
                    return m.spline.pieces[:, piece, order][None, :, None, None]

            kernel = evaluate_spline(safe_scores, piece_coefficient, knots=m.spline.knots, degree=m.spline.degree)
        elif m.query_conditioned:
            block_coefficients = rows(query_coefficients)
            if m.per_order:
                # Slice the gate operands once for every order, so their transposes combine all
                # order gradients locally before updating the full query buffer. Repeating the
                # slice per order produces nested updates that XLA can fuse into a GPU kernel
                # whose device stack overflows.
                order_inputs = rows(query_gate_input if m.endpoint else query_log_decay)
                if m.query_decay_mode == "cumulative":
                    # Every key's cumulative sums [b, h, 1, k, R], transposed once for all orders.
                    key_orders = jnp.swapaxes(key_log_decay, 1, 2)[:, :, None]
                else:
                    distance = jnp.maximum(query_positions[:, None] - key_positions[None, :], 0).astype(compute)

            def order_log_alpha(order):
                # Only one [B,H,Q,K] rate block at a time; no full pair-by-order tensor.
                projected = jnp.swapaxes(order_inputs[..., order], 1, 2)[..., None]
                if not m.endpoint:
                    return projected
                key_projected = key_gate[..., order]
                valid = (jnp.isfinite(projected) & jnp.isfinite(key_projected)
                         & jnp.isfinite(gate_log_rate[:, order, 0])[None, :, None, None])
                alpha = -gate_rate[..., order] * jax.nn.softplus(projected + key_projected)
                return jnp.where(valid, alpha, jnp.nan)

            def pair_coefficient(order):
                # [b, h, q, 1] per query; a key factor [b, h, 1, k] scales each key's degree-r term.
                coefficient = jnp.swapaxes(block_coefficients[..., order], 1, 2)[..., None]
                if m.key_conditioned:
                    coefficient = coefficient * jnp.swapaxes(key_factors[..., order], 1, 2)[:, :, None, :]
                if m.per_order and m.query_decay_mode == "cumulative":
                    # Each order's own cumulative decay exp(L_tr - L_ir), one difference per pair, before
                    # the polynomial sum: only one [B,H,Q,K] factor at a time, never a pair-by-order tensor.
                    # A nonfinite log alpha makes L nonfinite from its token on, poisoning those rows.
                    query_cumulative = jnp.swapaxes(order_inputs[..., order], 1, 2)[..., None]
                    order_gap = jnp.where(causal, query_cumulative - key_orders[..., order], 0.0)
                    coefficient = coefficient * jnp.exp(order_gap)
                elif m.per_order:
                    # Each order's own query-distance decay, before the polynomial sum.
                    alpha = order_log_alpha(order)
                    valid = jnp.isfinite(alpha) & (alpha <= 0)
                    factor = jnp.exp(jnp.where(valid, alpha, 0.0) * distance)
                    coefficient = jnp.where(valid, coefficient * factor, jnp.nan)
                return coefficient

            # The polynomial's input z = phi(s) per pair (attention/score_transform.py), at the masked entries'
            # zero score too (finite), whose weights are zeroed below as for every kernel. The identity is
            # safe_scores itself, so untransformed recipes trace exactly as before.
            inputs = transform_scores(safe_scores, m.score_transform)
            if m.negative_score_branch != "none":
                from scaffolds.transformer.attention.split_score import weights
                count = m.attention_degree + 1
                coefficients = [pair_coefficient(i) for i in range(count)]
                quartic = [pair_coefficient(i) for i in range(count, block_coefficients.shape[-1])]
                kernel, split_denominator = weights(safe_scores, coefficients, quartic, m.negative_score_branch)
            elif m.score_bias is not None:
                # Slice the query-side shift operand once for every order, as the gate operands above.
                block_shift = rows(score_bias_rows)

                def order_shift(order):
                    """beta_r [b, h, q, k] (r >= 1) on the block's causal pairs, zero on masked entries."""
                    if m.score_bias == "row":
                        return jnp.where(causal, jnp.swapaxes(block_shift[..., order - 1], 1, 2)[..., None], 0.0)
                    # Masked inputs are zeroed before tanh, so that a nonfinite future key input never meets
                    # a masked entry's zero cotangent through tanh's derivative. tanh saturates, so a
                    # nonfinite causal input is made invalid explicitly, poisoning its row.
                    inputs = jnp.where(causal, jnp.swapaxes(block_shift[..., order - 1], 1, 2)[..., None]
                                       + score_bias_key[..., order - 1], 0.0)
                    offset, amplitude = (array[:, order - 1][None, :, None, None] for array in score_bias_head)
                    beta = jnp.where(jnp.isfinite(inputs), offset + amplitude * jnp.tanh(inputs), jnp.nan)
                    return jnp.where(causal, beta, 0.0)

                def order_term(order):
                    """c_r G_r (z + beta_r)^r [b, h, q, k], an explicit power; order zero is c_0 G_0, unshifted."""
                    if order == 0:
                        return jnp.broadcast_to(pair_coefficient(0), safe_scores.shape)
                    return pair_coefficient(order) * (inputs + order_shift(order)) ** order

                # Every order has its own base, so no Horner recurrence and no expansion into unshifted
                # powers: one [B,H,Q,K] block per order, never a pair-by-order tensor.
                kernel = order_term(0)
                for order in range(1, m.attention_degree + 1):
                    kernel = kernel + order_term(order)
            else:
                kernel = jnp.broadcast_to(pair_coefficient(m.attention_degree), safe_scores.shape)
                for order in range(m.attention_degree - 1, -1, -1):
                    kernel = kernel * inputs + pair_coefficient(order)
            if m.decayed and not m.per_order:
                kernel = kernel * jnp.exp(gap)
                if m.query_decay_mode == "query_distance":
                    kernel = jnp.where(valid_decay, kernel, jnp.nan)
        else:
            kernel = (_learned_polynomial(safe_scores, m.polynomial_coefficients, dtype=compute)
                      if m.polynomial_coefficients is not None
                      else square_sum_polynomial(safe_scores, m.polynomial_square_factors, m.attention_degree,
                                                 dtype=compute)
                      if m.nonnegative
                      else _taylor_polynomial(safe_scores, m.attention_degree) if m.quadratic_mode == "fixed"
                      else _quadratic_polynomial(safe_scores, m.coefficients, m.quadratic_mode, dtype=compute))
        invalid_kernel = ~jnp.isfinite(kernel)
        if m.negative_score_branch != "none" and split_denominator is not None:
            invalid_kernel |= (safe_scores < 0) & ~jnp.isfinite(split_denominator)
        if m.nonnegative:
            # A sum of squares may be exactly zero at a common real root; never negative.
            invalid_kernel = invalid_kernel | (kernel < 0)
        elif not m.signed:
            invalid_kernel = invalid_kernel | (kernel <= 0)
    if m.score_prefactor != "none":
        # w = f(s) k: the prefactor of the raw score multiplies the kernel value, decay included.
        kernel = kernel * prefactor_values(jnp.where(causal, scores, 0.0), m.score_prefactor)
        invalid_kernel = invalid_kernel | ~jnp.isfinite(kernel)
    kernel = jnp.where(causal, kernel, 0.0)
    if m.rational:
        factor_values = [_learned_polynomial(safe_scores, factor, dtype=compute)
                         for factor in m.denominator_factor_arrays]
        denominator = (factor_values[0] if len(factor_values) == 1
                       else jnp.square(factor_values[0]) + jnp.square(factor_values[1]))
        invalid_kernel = invalid_kernel | ~jnp.isfinite(denominator)
        denominator = jnp.where(causal, denominator, 0.0)
        normalizer = jnp.sum(denominator, axis=-1, keepdims=True, dtype=compute)
    else:
        denominator = kernel
        normalizer = jnp.sum(kernel, axis=-1, keepdims=True, dtype=compute)
    invalid_score = ~jnp.isfinite(scores)
    invalid_normalizer = ((~jnp.isfinite(normalizer)) | (
        (normalizer == 0) if m.signed else (normalizer <= 0)
    )) if m.attention_normalization else jnp.zeros_like(normalizer, dtype=bool)
    invalid_row = (
        jnp.any(causal & (invalid_score | invalid_kernel), axis=-1, keepdims=True)
        | invalid_normalizer
    )
    weights = kernel / normalizer if m.attention_normalization else kernel
    output = jnp.einsum(
        "bhqk,bkhd->bqhd", weights, v.astype(compute),
        preferred_element_type=compute,
    )
    output = jnp.where(jnp.swapaxes(invalid_row, 1, 2), jnp.nan, output)
    output = output.astype(output_dtype)
    if m.signed:
        output = jnp.where(jnp.all(jnp.isfinite(output), axis=-1, keepdims=True), output, jnp.nan)
    # A shifted exponential returns its rows' shifts [b, q, h] beside the output, in the compute dtype.
    result = (output, jnp.swapaxes(shift[..., 0], 1, 2)) if m.exp_shift == "row_max" else output
    if not return_diagnostics:
        return result
    diagnostics = {
        "score_min": jnp.min(jnp.where(measured, scores, jnp.inf)),
        "score_max": jnp.max(jnp.where(measured, scores, -jnp.inf)),
        "kernel_min": jnp.min(jnp.where(measured, kernel, jnp.inf)),
        "kernel_max": jnp.max(jnp.where(measured, kernel, -jnp.inf)),
        "normalizer_min": jnp.min(jnp.where(actual_rows[None, None, :, None], normalizer, jnp.inf)),
        "normalizer_max": jnp.max(jnp.where(actual_rows[None, None, :, None], normalizer, -jnp.inf)),
        "invalid_score_count": jnp.sum(measured & invalid_score, dtype=jnp.int32),
        "invalid_kernel_count": jnp.sum(measured & invalid_kernel, dtype=jnp.int32),
        "invalid_normalizer_count": jnp.sum(actual_rows[None, None, :, None] & invalid_normalizer, dtype=jnp.int32),
    }
    if m.negative_score_branch != "none":
        negative = measured & (scores < 0)
        diagnostics["split_negative_abs_weight_sum"] = jnp.sum(jnp.where(negative, jnp.abs(kernel), 0.))
        diagnostics["split_total_abs_weight_sum"] = jnp.sum(jnp.where(measured, jnp.abs(kernel), 0.))
        row_mass = jnp.sum(jnp.where(measured, jnp.abs(kernel), 0.), axis=-1)
        diagnostics["split_nonzero_row_count"] = jnp.sum(row_mass > 0)
        for threshold in (2, 8):
            tail_mass = jnp.sum(jnp.where(measured & (scores < -threshold), jnp.abs(kernel), 0.), axis=-1)
            diagnostics[f"split_below_minus{threshold}_abs_weight_sum"] = jnp.sum(tail_mass)
            diagnostics[f"split_below_minus{threshold}_row_fraction_sum"] = jnp.sum(
                tail_mass / jnp.where(row_mass > 0, row_mass, 1.))
        if split_denominator is not None:
            diagnostics["split_negative_score_count"] = jnp.sum(negative)
            diagnostics["split_denominator_abs_min"] = jnp.min(jnp.where(negative, jnp.abs(split_denominator), jnp.inf))
            diagnostics["split_negative_denominator_count"] = jnp.sum(negative & (split_denominator < 0))
    if m.spline is not None:
        diagnostics.update(score_coverage(scores, measured, m.spline.knots))
    if m.endpoint and m.per_order:
        summaries = [
            (jnp.sum(jnp.where(measured, order_log_alpha(r), 0.0), axis=(0, 2, 3)),
             jnp.min(jnp.where(measured, order_log_alpha(r), jnp.inf), axis=(0, 2, 3)),
             jnp.max(jnp.where(measured, order_log_alpha(r), -jnp.inf), axis=(0, 2, 3)))
            for r in range(m.attention_degree + 1)]
        diagnostics.update({f"forget_gate_log_alpha_{name}": jnp.stack(
            [summary[index] for summary in summaries], axis=-1)
            for index, name in enumerate(("sum", "min", "max"))})
    elif m.endpoint:
        diagnostics.update({
            "forget_gate_log_alpha_sum": jnp.sum(jnp.where(measured, query_decay, 0.0), axis=(0, 2, 3)),
            "forget_gate_log_alpha_min": jnp.min(jnp.where(measured, query_decay, jnp.inf), axis=(0, 2, 3)),
            "forget_gate_log_alpha_max": jnp.max(jnp.where(measured, query_decay, -jnp.inf), axis=(0, 2, 3)),
        })
    if not m.attention_normalization:
        # This sum is observed, never divided by. It may be zero or infinite
        # while the weighted output is finite, and must not stop training.
        for suffix in ("min", "max"):
            diagnostics[f"weight_sum_{suffix}"] = diagnostics.pop(f"normalizer_{suffix}")
        diagnostics["invalid_weight_sum_count"] = diagnostics.pop("invalid_normalizer_count")
        diagnostics["invalid_output_count"] = jnp.sum(
            actual_rows[None, :, None, None] & ~jnp.isfinite(output), dtype=jnp.int32,
        )
    if m.rational:
        diagnostics.update({
            "denominator_min": jnp.min(jnp.where(measured, denominator, jnp.inf)),
            "denominator_max": jnp.max(jnp.where(measured, denominator, -jnp.inf)),
        })
    if m.extended_diagnostics:
        actual = actual_rows[None, None, :, None]
        cancellation = jnp.sum(jnp.abs(denominator), axis=-1, keepdims=True) / jnp.abs(normalizer)
        diagnostics.update({
            ("min_abs_normalizer" if m.attention_normalization else "min_abs_weight_sum"):
                jnp.min(jnp.where(actual, jnp.abs(normalizer), jnp.inf)),
            "negative_weight_count": jnp.sum(measured & (weights < 0), dtype=jnp.int32),
            "negative_kernel_count": jnp.sum(measured & (kernel < 0), dtype=jnp.int32),
            "causal_entry_count": jnp.sum(measured, dtype=jnp.int32) * batch * heads,
            "cancellation_ratio_max": jnp.max(jnp.where(actual, cancellation, -jnp.inf)),
            "cancellation_sum": jnp.sum(jnp.where(actual, cancellation, 0.0)),
            "row_count": jnp.sum(actual_rows, dtype=jnp.int32) * batch * heads,
            "invalid_output_count": jnp.sum(actual_rows[None, :, None, None] & ~jnp.isfinite(output), dtype=jnp.int32),
        })
    if m.score_bias is not None:
        diagnostics.update(_score_bias_statistics(m, safe_scores, measured, actual_rows, block_shift, order_shift,
                                                  order_term, v, compute))
    if m.score_transform != "identity" and m.query_conditioned:
        diagnostics.update(_score_transform_statistics(safe_scores, inputs, measured, pair_coefficient,
                                                       m.attention_degree))
    if m.exp_shift == "row_max":
        # The kernel and weight-sum diagnostics above describe the shifted weights e^(logit - m_t); these, the shifts.
        actual = actual_rows[None, None, :, None]
        diagnostics.update({"exp_shift_min": jnp.min(jnp.where(actual, shift, jnp.inf)),
                            "exp_shift_max": jnp.max(jnp.where(actual, shift, -jnp.inf))})
    return result, jax.lax.stop_gradient(diagnostics)


def _score_transform_statistics(scores, inputs, measured, pair_coefficient, degree, *, scaled_slope=False):
    """Score-transform measurements on one block, per head over measured pairs unless stated: sums, square sums
    and extrema of the raw scores s and of the polynomial inputs z = phi(s); the raw scores below zero; the pairs
    where the polynomial decreases in its input, dW/dz = sum_(r=1..m) r c_r z^(r-1) < 0; and histograms of s and
    of z pooled over heads, on the score biases' edges (bins as for z_r there). Sums, extrema and counts, which
    the scan reduces over blocks. With ``scaled_slope`` (z = e^s, whose powers overflow) the slope's sign comes from
    dW/dz / max(1, |z|)^(m-1), the reversed Horner sum in 1/z where |z| > 1: the same sign, never overflowing."""
    batch = scores.shape[0]
    pairs = jnp.broadcast_to(measured, scores.shape)
    axes = (0, 2, 3)
    count = partial(jnp.sum, dtype=jnp.int32)
    bins = len(HISTOGRAM_EDGES) + 1

    def histogram(values):
        index = jnp.clip(jnp.floor(values) - (HISTOGRAM_EDGES[0] - 1), 0, bins - 1)
        index = jnp.where(pairs & ~jnp.isnan(values), index, bins).astype(jnp.int32)
        return jnp.bincount(index.ravel(), length=bins + 1)[:bins].astype(jnp.int32)

    # Horner's rule for the derivative in z, each query's own coefficients [b, h, q, 1].
    small = jnp.abs(inputs) <= 1.0 if scaled_slope else True
    inner = jnp.where(small, inputs, 0.0) if scaled_slope else inputs
    slope = jnp.broadcast_to(degree * pair_coefficient(degree), scores.shape)
    for order in range(degree - 1, 0, -1):
        slope = slope * inner + order * pair_coefficient(order)
    if scaled_slope:
        # sum_r r c_r z^(r-1) / z^(m-1) = sum_r r c_r (1/z)^(m-r); |z|^(m-1) > 0 leaves the sign, up to sign(z)^(m-1).
        inverse = 1.0 / jnp.where(small, 1.0, inputs)
        reversed_slope = jnp.broadcast_to(pair_coefficient(1), scores.shape)
        for order in range(2, degree + 1):
            reversed_slope = reversed_slope * inverse + order * pair_coefficient(order)
        sign = jnp.where(inputs < 0, -1.0, 1.0) if (degree - 1) % 2 else 1.0
        slope = jnp.where(small, slope, sign * reversed_slope)
    stats = {"score_transform_pair_count": count(measured) * batch,
             "score_transform_raw_negative_count": count(pairs & (scores < 0), axis=axes),
             "score_transform_decreasing_count": count(pairs & (slope < 0), axis=axes)}
    for name, values in (("raw", scores), ("input", inputs)):
        stats.update({
            f"score_transform_{name}_sum": jnp.sum(jnp.where(pairs, values, 0.0), axis=axes),
            f"score_transform_{name}_sumsq": jnp.sum(jnp.where(pairs, values * values, 0.0), axis=axes),
            f"score_transform_{name}_min": jnp.min(jnp.where(pairs, values, jnp.inf), axis=axes),
            f"score_transform_{name}_max": jnp.max(jnp.where(pairs, values, -jnp.inf), axis=axes),
            f"score_transform_{name}_histogram": histogram(values),
        })
    return stats


def _score_bias_statistics(m, scores, measured, actual_rows, block_shift, order_shift, order_term, v, compute):
    """Score-bias measurements on one block, per head and order r = 1..m unless stated: beta over the
    block's real tokens (row shifts) or measured pairs (pair shifts); z_r = s + beta_r over measured
    pairs, with a histogram pooled over heads [m, bins]; the order terms T_r = c_r G_r z_r^r for
    r = 0..m (T_0 = c_0 G_0); and cancellation across orders, per pair (sum_r |T_r| / |sum_r T_r|, over
    pairs whose kernel is nonzero) and per row (sum_r ||o_r|| / ||o||, o_r = sum_i T_r v_i, over rows
    whose output is nonzero). Sums, square sums, extrema and counts, which the scan reduces over blocks."""
    batch = scores.shape[0]
    pairs = jnp.broadcast_to(measured, scores.shape)
    axes = (0, 2, 3)
    count = partial(jnp.sum, dtype=jnp.int32)
    stats = {"score_bias_pair_count": count(measured) * batch}
    if m.score_bias == "row":
        tokens = actual_rows[None, :, None, None]  # rows of [b, q, h, m]
        stats.update({
            "score_bias_beta_sum": jnp.sum(jnp.where(tokens, block_shift, 0.0), axis=(0, 1)),
            "score_bias_beta_sumsq": jnp.sum(jnp.where(tokens, block_shift * block_shift, 0.0), axis=(0, 1)),
            "score_bias_beta_min": jnp.min(jnp.where(tokens, block_shift, jnp.inf), axis=(0, 1)),
            "score_bias_beta_max": jnp.max(jnp.where(tokens, block_shift, -jnp.inf), axis=(0, 1)),
            "score_bias_beta_count": count(actual_rows) * batch,
        })
    # Histogram bin j covers [e_0 + j - 1, e_0 + j) for edges e_0 = -16, ..., 16; bins 0 and 33 collect
    # the under- and overflow, and masked or NaN entries go to a discarded last bin.
    bins = len(HISTOGRAM_EDGES) + 1
    orders = {}
    total = magnitude = output = norms = 0.0
    values = v.astype(compute)
    for order in range(m.attention_degree + 1):
        term = jnp.where(pairs, order_term(order), 0.0)
        total, magnitude = total + term, magnitude + jnp.abs(term)
        partial_output = jnp.einsum("bhqk,bkhd->bqhd", term, values, preferred_element_type=compute)
        output, norms = output + partial_output, norms + jnp.linalg.norm(partial_output, axis=-1)
        measured_order = {
            "term_abs_sum": jnp.sum(jnp.abs(term), axis=axes),
            "term_sumsq": jnp.sum(term * term, axis=axes),
            "term_row_abs": jnp.sum(jnp.abs(term), axis=-1),
        }
        if order:
            beta = order_shift(order)
            z = scores + beta
            index = jnp.clip(jnp.floor(z) - (HISTOGRAM_EDGES[0] - 1), 0, bins - 1)
            index = jnp.where(pairs & ~jnp.isnan(z), index, bins).astype(jnp.int32)
            measured_order.update({
                "z_sum": jnp.sum(jnp.where(pairs, z, 0.0), axis=axes),
                "z_sumsq": jnp.sum(jnp.where(pairs, z * z, 0.0), axis=axes),
                "z_min": jnp.min(jnp.where(pairs, z, jnp.inf), axis=axes),
                "z_max": jnp.max(jnp.where(pairs, z, -jnp.inf), axis=axes),
                "z_negative_count": count(pairs & (z < 0), axis=axes),
                "z_near_zero_count": count(pairs & (jnp.abs(z) < NEAR_ZERO), axis=axes),
                "z_histogram": jnp.bincount(index.ravel(), length=bins + 1)[:bins].astype(jnp.int32),
            })
            if m.score_bias == "pair":
                measured_order.update({
                    "beta_sum": jnp.sum(jnp.where(pairs, beta, 0.0), axis=axes),
                    "beta_sumsq": jnp.sum(jnp.where(pairs, beta * beta, 0.0), axis=axes),
                    "beta_min": jnp.min(jnp.where(pairs, beta, jnp.inf), axis=axes),
                    "beta_max": jnp.max(jnp.where(pairs, beta, -jnp.inf), axis=axes),
                })
        for name, value in measured_order.items():
            orders.setdefault(name, []).append(value)
    # Each row's share of its summed |T_r| over orders, on rows where that sum is nonzero.
    row_abs = jnp.stack(orders.pop("term_row_abs"), axis=-1)  # [b, h, q, m+1]
    row_total = jnp.sum(row_abs, axis=-1, keepdims=True)
    shared = actual_rows[None, None, :, None] & (row_total > 0)
    stats["score_bias_term_row_share_sum"] = jnp.sum(
        jnp.where(shared, row_abs / jnp.where(shared, row_total, 1.0), 0.0), axis=(0, 2))
    stats["score_bias_term_row_count"] = count(shared[..., 0], axis=(0, 2))
    for name, value in orders.items():
        stats[f"score_bias_{name}"] = jnp.stack(value, axis=0 if name == "z_histogram" else -1)
    nonzero = pairs & (total != 0)
    pair_ratio = magnitude / jnp.where(nonzero, jnp.abs(total), 1.0)
    norm = jnp.linalg.norm(output, axis=-1)  # [b, q, h]
    real = actual_rows[None, :, None]
    rows = real & (norm > 0)
    value_ratio = norms / jnp.where(rows, norm, 1.0)
    stats.update({
        "score_bias_pair_cancellation_sum": jnp.sum(jnp.where(nonzero, pair_ratio, 0.0), axis=axes),
        "score_bias_pair_cancellation_max": jnp.max(jnp.where(nonzero, pair_ratio, -jnp.inf), axis=axes),
        "score_bias_pair_cancellation_count": count(nonzero, axis=axes),
        "score_bias_pair_zero_kernel_count": count(pairs & (total == 0), axis=axes),
        "score_bias_value_cancellation_sum": jnp.sum(jnp.where(rows, value_ratio, 0.0), axis=(0, 1)),
        "score_bias_value_cancellation_max": jnp.max(jnp.where(rows, value_ratio, -jnp.inf), axis=(0, 1)),
        "score_bias_value_cancellation_count": count(rows, axis=(0, 1)),
        "score_bias_value_zero_output_count": count(real & (norm == 0), axis=(0, 1)),
    })
    return stats


def blocked_dot_product_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    attention_degree: int | None = None,
    attention_normalization: bool = True,
    coefficients: jax.Array | None = None,
    quadratic_mode: str = "fixed",
    polynomial_coefficients: jax.Array | None = None,
    polynomial_square_factors: jax.Array | None = None,
    query_polynomial_coefficients: jax.Array | None = None,
    key_polynomial_factors: jax.Array | None = None,
    query_log_decay: jax.Array | None = None,
    query_decay_mode: str = "cumulative",
    query_gate_input: jax.Array | None = None,
    key_gate_input: jax.Array | None = None,
    gate_log_rate: jax.Array | None = None,
    spline_knots: tuple[float, ...] | None = None,
    spline_coefficients: jax.Array | None = None,
    query_spline_coefficients: jax.Array | None = None,
    score_bias_row_shift: jax.Array | None = None,
    score_bias_query_input: jax.Array | None = None,
    score_bias_key_input: jax.Array | None = None,
    score_bias_offset: jax.Array | None = None,
    score_bias_amplitude: jax.Array | None = None,
    score_transform: str = "identity",
    score_prefactor: str = "none",
    negative_score_branch: str = "none",
    score_mlp_amplitude: jax.Array | None = None,
    score_mlp_offset: jax.Array | None = None,
    score_mlp_slope: jax.Array | None = None,
    score_mlp_form: str = "kernel",
    score_mlp_output_bias: jax.Array | None = None,
    query_block_size: int = QUERY_BLOCK_SIZE,
    return_diagnostics: bool = False,
    exp_shift: str = "none",
    **denominators,
) -> jax.Array | tuple[jax.Array, dict[str, jax.Array]]:
    """Attend to the full causal prefix using bounded, recomputed score blocks.

    Inputs are post-RoPE [batch, time, heads, channels]. Polynomial and reduction
    arithmetic is FP32, and the result has V's dtype. The same blocked path is
    used for every degree and the exact-exponential control. No scores are
    shifted in the Taylor branch. A checkpointed scan body prevents retaining
    the [batch, heads, query_block, time] intermediates for every block/layer.

    Invalid causal scores, nonfinite kernels, and invalid normalizers poison
    their rows with NaN. Even Taylor and positive learned kernels must stay
    positive; odd Taylor and unrestricted quadratics permit signed/zero kernels
    and negative nonzero normalizers. Stable exact exponentials may underflow to zero.
    Without normalization, the exponential, fixed Taylor, or learned polynomial
    kernel multiplies V directly; its row sum is measured but never divided by.
    Learned polynomial coefficients ([m+1] or [heads, m+1]) permit signed kernels;
    with normalization they divide by the signed row sum like odd Taylor kernels.
    Query coefficients [batch,time,heads,m+1] instead define one unnormalized
    polynomial of degree m>=1 for each query and head; key factors of the same shape
    multiply each key's degree-r term, giving the pair coefficient c_r(t) f_r(i).
    A forget gate's cumulative log decay L [batch,time,heads] (FP32, nonincreasing in time)
    multiplies each query-coefficient weight by exp(L_t - L_i), evaluated as one difference,
    and adds L_t - L_i to every softmax or unnormalized exponential score (the Forgetting
    Transformer); score diagnostics describe the scores before the decay. With
    ``query_decay_mode="query_distance"``, the same array holds raw FP32 log alpha_t instead:
    each polynomial weight is multiplied by exp((t-i)*log alpha_t), and softmax and the
    unnormalized exponential add (t-i)*log alpha_t to every score (softmax's row maximum is
    taken over the decayed logits). Gates from intervening tokens are unused. A nonfinite or
    positive raw log alpha poisons its query.
    Alternatively, with query coefficients, softmax, or the unnormalized exponential, endpoint operands
    query_gate_input/key_gate_input [B,T,H] and gate_log_rate [H,1] replace query_log_decay in the
    query-distance mode and yield the pair's log alpha_ti = -exp(gate_log_rate) softplus(query_input_t
    + key_input_i): each polynomial weight is multiplied by exp((t-i)*log alpha_ti), and softmax and the
    unnormalized exponential add (t-i)*log alpha_ti to every score (softmax's row maximum again over the
    decayed logits). A nonfinite input or log rate poisons the rows of the causal pairs it enters.
    Only token projections are stored; pair rates and their causal diagnostics are computed in blocks.
    Per-order gates add an R=m+1 axis for query coefficients, so that each coefficient term gets
    its own decay before the polynomial sum: the endpoint operands (rates [H,R,1]) or the raw log
    alpha [B,T,H,R] in query-distance mode, or in cumulative mode each order's own cumulative
    sum L [B,T,H,R], multiplying the degree-r term by exp(L_tr - L_ir); a nonfinite L poisons
    its rows. Parameters and diagnostics retain order zero.
    Square factors ([m+1] or [heads, m+1], even m) give q1^2 + q2^2: nonnegative
    kernel values, exact zeros allowed, and only a positive row sum is valid.
    Denominator coefficients ([d] or [heads, d]) with learned polynomial coefficients
    give the rational kernel p_a(s) / sum_j p_b(s_j), p_b(s) = 1 + sum_r b_r s^r: the
    numerator weights and the denominator sum are signed, and only an exactly zero
    or nonfinite denominator sum is invalid. ``denominators`` holds that one array under
    any name of ``rational_polynomial.DENOMINATOR_KINDS``: coefficients or square
    factors, with the constant fixed at 1 or learned. Its ``kernel_*`` diagnostics describe
    the numerator, ``denominator_*`` the denominator values, and the cancellation
    ratio is sum_j |p_b(s_j)| / |sum_j p_b(s_j)|.
    ``spline_knots`` (distinct knots) with B-spline coefficients, static ``spline_coefficients``
    ([n] or [heads, n]) or ``query_spline_coefficients`` [batch,time,heads,n], n = len(knots) +
    attention_degree - 1, gives the unnormalized signed kernel f(s) = sum_j theta_j B_j(s) of
    attention/spline.py, continued past the end knots by its end pieces; invalid rows follow the
    signed learned polynomial's rules. Its diagnostics add per-head score coverage (``spline_*``).
    Per-degree score biases (attention/score_bias.py) of query coefficients, alone or with per-order
    endpoint gates, replace order r's s_ti^r by (s_ti + beta_r(t,i))^r for r = 1..m: a row shift
    ``score_bias_row_shift`` beta_r(t) [batch,time,heads,m], or the pair shift b_r + a_r tanh(p_tr + q_ir)
    from ``score_bias_query_input`` p and ``score_bias_key_input`` q [batch,time,heads,m] with
    ``score_bias_offset`` b and ``score_bias_amplitude`` a [heads,m]. Each order's power is evaluated
    explicitly in its own [batch, heads, query_block, keys] block; masked entries enter with zero shift.
    The causal strips train score-bias recipes on the blocked backend with this arithmetic, and the scan
    is their reference (tests, acceptance, and every score-bias run's diagnostics). Its diagnostics
    add per-head, per-order measurements (``score_bias_*``):
    shifts, shifted scores and their histogram, order terms, and cancellation across orders.
    ``score_transform`` (attention/score_transform.py; query coefficients alone, without key factors, decay,
    or score biases) evaluates the polynomial at z_ti = phi(s_ti) in place of s_ti: "softplus" or "abs";
    "identity" (the default) is the untransformed kernel, traced exactly as before. Masked entries evaluate
    phi at their zero score and are zeroed with the kernel; a nonfinite score still poisons its row. The causal
    strips train transformed recipes and the scan diagnoses them, adding per-head measurements
    (``score_transform_*``): raw-score and input moments and extrema, raw scores below zero, pairs where the
    polynomial decreases in z, and histograms of s and z pooled over heads.
    A score MLP takes amplitudes and offsets [batch,time,heads,J] and slopes [heads,J].
    Its kernel is sum_j a_j SiLU(w_j s+b_j), or exp(s) (1+that sum) for exp_residual.
    A per-head output bias [heads,1] adds to the kernel before weighting V and diagnostics;
    this bias requires the pure kernel form without decay. The caller supplies any width
    scaling in the amplitudes. Historical unbiased MLPs may use cumulative decay.
    ``exp_shift="row_max"`` (the unnormalized exponential, with any decay or score functions) evaluates
    e^(logit - m_t), m_t the largest causal logit of row t, a constant to differentiation, and returns
    ``(output, m)`` with m [batch, time, heads] in FP32 in place of the output: head RMSNorm takes both
    (attention/output_scaling.py). Its kernel and weight-sum diagnostics describe the shifted weights, and
    ``exp_shift_min``/``exp_shift_max`` the shifts.
    Diagnostics exclude padded queries and masked future entries.
    """
    return _blocked_scan(
        q, k, v, compute=jnp.float32, attention_degree=attention_degree,
        attention_normalization=attention_normalization, coefficients=coefficients, quadratic_mode=quadratic_mode,
        polynomial_coefficients=polynomial_coefficients, polynomial_square_factors=polynomial_square_factors,
        query_polynomial_coefficients=query_polynomial_coefficients, key_polynomial_factors=key_polynomial_factors,
        query_log_decay=query_log_decay, query_decay_mode=query_decay_mode, query_gate_input=query_gate_input,
        key_gate_input=key_gate_input, gate_log_rate=gate_log_rate, spline_knots=spline_knots,
        spline_coefficients=spline_coefficients, query_spline_coefficients=query_spline_coefficients,
        score_bias_row_shift=score_bias_row_shift, score_bias_query_input=score_bias_query_input,
        score_bias_key_input=score_bias_key_input, score_bias_offset=score_bias_offset,
        score_bias_amplitude=score_bias_amplitude, score_transform=score_transform, score_prefactor=score_prefactor, negative_score_branch=negative_score_branch,
        score_mlp_amplitude=score_mlp_amplitude, score_mlp_offset=score_mlp_offset,
        score_mlp_slope=score_mlp_slope, score_mlp_form=score_mlp_form,
        score_mlp_output_bias=score_mlp_output_bias,
        query_block_size=query_block_size, return_diagnostics=return_diagnostics, exp_shift=exp_shift,
        **denominators,
    )


def _blocked_scan(q, k, v, *, compute, attention_degree=None, attention_normalization=True, coefficients=None,
                  quadratic_mode="fixed", polynomial_coefficients=None, polynomial_square_factors=None,
                  query_polynomial_coefficients=None, key_polynomial_factors=None, query_log_decay=None,
                  query_decay_mode="cumulative", query_gate_input=None, key_gate_input=None, gate_log_rate=None,
                  spline_knots=None, spline_coefficients=None, query_spline_coefficients=None,
                  score_bias_row_shift=None, score_bias_query_input=None, score_bias_key_input=None,
                  score_bias_offset=None, score_bias_amplitude=None, score_transform="identity", score_prefactor="none", negative_score_branch="none",
                  score_mlp_amplitude=None, score_mlp_offset=None, score_mlp_slope=None,
                  score_mlp_form="kernel", score_mlp_output_bias=None,
                  query_block_size=QUERY_BLOCK_SIZE, return_diagnostics=False, exp_shift="none", **denominators):
    """blocked_dot_product_attention with its arithmetic in ``compute``: FP32 there, FP64 only
    in exact-arithmetic tests of the strips against the scan."""
    m = _mechanism(
        q, k, v, compute, query_block_size, "query_block_size", attention_degree=attention_degree,
        attention_normalization=attention_normalization, coefficients=coefficients, quadratic_mode=quadratic_mode,
        polynomial_coefficients=polynomial_coefficients, polynomial_square_factors=polynomial_square_factors,
        query_polynomial_coefficients=query_polynomial_coefficients, key_polynomial_factors=key_polynomial_factors,
        query_log_decay=query_log_decay, query_decay_mode=query_decay_mode, query_gate_input=query_gate_input,
        key_gate_input=key_gate_input, gate_log_rate=gate_log_rate, spline_knots=spline_knots,
        spline_coefficients=spline_coefficients, query_spline_coefficients=query_spline_coefficients,
        score_bias_row_shift=score_bias_row_shift, score_bias_query_input=score_bias_query_input,
        score_bias_key_input=score_bias_key_input, score_bias_offset=score_bias_offset,
        score_bias_amplitude=score_bias_amplitude, score_transform=score_transform, score_prefactor=score_prefactor, negative_score_branch=negative_score_branch,
        score_mlp_amplitude=score_mlp_amplitude, score_mlp_offset=score_mlp_offset,
        score_mlp_slope=score_mlp_slope, score_mlp_form=score_mlp_form,
        score_mlp_output_bias=score_mlp_output_bias, exp_shift=exp_shift, **denominators,
    )
    batch, time, heads, qk_dim = q.shape
    # Avoid excessive padding for short CPU/reference checks; production uses 128.
    block_size = min(query_block_size, time)
    block_count = (time + block_size - 1) // block_size
    pad = block_count * block_size - time
    queries = jnp.pad(q, ((0, 0), (0, pad), (0, 0), (0, 0)))
    queries = queries.reshape(batch, block_count, block_size, heads, qk_dim)
    queries = jnp.swapaxes(queries, 0, 1)
    padded_coefficients = key_factors = padded_query_gate_input = key_gate = gate_rate = None
    log_decay = padded_log_decay = None
    if m.query_conditioned:
        padded_coefficients = jnp.pad(query_polynomial_coefficients.astype(compute),
                                      ((0, 0), (0, pad), (0, 0), (0, 0)))
        key_factors = key_polynomial_factors.astype(compute) if m.key_conditioned else None
    if m.endpoint:
        padded_query_gate_input = jnp.pad(query_gate_input.astype(compute),
                                          ((0, 0), (0, pad), (0, 0)) + (((0, 0),) if m.per_order else ()),
                                          mode="edge")
        key_gate = jnp.swapaxes(key_gate_input.astype(compute), 1, 2)[:, :, None, :]
        gate_rate = jnp.exp(gate_log_rate[..., 0].astype(compute))[None, :, None, None]
    elif m.decayed:
        log_decay = query_log_decay.astype(compute)
        # Repeat the final gate on padded queries; these rows never enter the output or diagnostics.
        padded_log_decay = jnp.pad(log_decay, ((0, 0), (0, pad), (0, 0))
                                   + (((0, 0),) if m.per_order else ()), mode="edge")
    spline_pieces = None
    if m.spline is not None and m.spline.query:
        # One fixed linear map per query and head, before any per-score work.
        spline_pieces = jnp.pad(to_pieces(query_spline_coefficients, m.spline.knots, m.spline.degree, compute),
                                ((0, 0), (0, pad), (0, 0), (0, 0), (0, 0)))
    score_bias_rows = score_bias_key = score_bias_head = None
    if m.score_bias is not None:
        # Padded queries never enter the output or the diagnostics.
        score_bias_rows = jnp.pad((score_bias_row_shift if m.score_bias == "row" else score_bias_query_input)
                                  .astype(compute), ((0, 0), (0, pad), (0, 0), (0, 0)))
        if m.score_bias == "pair":
            score_bias_key = jnp.swapaxes(score_bias_key_input.astype(compute), 1, 2)[:, :, None]
            score_bias_head = (score_bias_offset.astype(compute), score_bias_amplitude.astype(compute))
    padded_amplitude = padded_offset = None
    if m.score_mlp:
        padded_amplitude, padded_offset = (jnp.pad(array.astype(compute),
                                                   ((0, 0), (0, pad), (0, 0), (0, 0)))
                                            for array in (score_mlp_amplitude, score_mlp_offset))
    starts = jnp.arange(block_count, dtype=jnp.int32) * block_size
    key_positions = jnp.arange(time)

    def attend_block(_, inputs):
        query, start = inputs
        return None, _attend_block(
            m, query, start, lambda array: jax.lax.dynamic_slice_in_dim(array, start, block_size, axis=1),
            block_size=block_size, time=time, key_positions=key_positions, k=k, v=v,
            query_coefficients=padded_coefficients, key_factors=key_factors,
            query_gate_input=padded_query_gate_input, key_gate=key_gate, gate_log_rate=gate_log_rate,
            gate_rate=gate_rate, query_log_decay=padded_log_decay, key_log_decay=log_decay,
            compute=compute, output_dtype=v.dtype, return_diagnostics=return_diagnostics,
            spline_pieces=spline_pieces, score_bias_rows=score_bias_rows, score_bias_key=score_bias_key,
            score_bias_head=score_bias_head,
            score_mlp_amplitude=padded_amplitude, score_mlp_offset=padded_offset,
        )

    _, result = jax.lax.scan(
        jax.checkpoint(attend_block, prevent_cse=False), None, (queries, starts),
    )
    if return_diagnostics:
        output_blocks, per_block = result
        diagnostics = {
            name: (jnp.min(values, axis=0 if name.startswith(PER_HEAD_DIAGNOSTICS) else None)
                   if name.endswith("_min") or name.startswith("min_abs_") else
                   jnp.max(values, axis=0 if name.startswith(PER_HEAD_DIAGNOSTICS) else None)
                   if name.endswith("_max") else
                   jnp.sum(values, axis=0 if name.startswith(PER_HEAD_DIAGNOSTICS) else None))
            for name, values in per_block.items()
        }
        if "split_denominator_abs_min" in diagnostics:
            diagnostics["split_denominator_abs_min"] = jnp.where(
                diagnostics["split_negative_score_count"] > 0, diagnostics["split_denominator_abs_min"], 1.)
        if "split_nonzero_row_count" in diagnostics:
            for threshold in (2, 8):
                name = f"split_below_minus{threshold}_row_fraction"
                diagnostics[name + "_mean"] = diagnostics.pop(name + "_sum") / jnp.maximum(
                    diagnostics["split_nonzero_row_count"], 1)
        if m.endpoint:
            diagnostics["forget_gate_log_alpha_mean"] = diagnostics.pop("forget_gate_log_alpha_sum") / (batch * time * (time + 1) / 2)
        if m.extended_diagnostics:
            diagnostics["negative_weight_fraction"] = diagnostics["negative_weight_count"] / diagnostics["causal_entry_count"]
            diagnostics["negative_kernel_fraction"] = diagnostics["negative_kernel_count"] / diagnostics["causal_entry_count"]
            diagnostics["cancellation_ratio_mean"] = diagnostics.pop("cancellation_sum") / diagnostics["row_count"]
    else:
        output_blocks = result
    if m.exp_shift == "row_max":
        output_blocks, shift_blocks = output_blocks
    output = jnp.swapaxes(output_blocks, 0, 1).reshape(batch, block_count * block_size, heads, v.shape[-1])
    output = output[:, :time]
    if m.exp_shift == "row_max":
        # The rows' shifts [batch, time, heads] beside the output.
        shift = jnp.swapaxes(shift_blocks, 0, 1).reshape(batch, block_count * block_size, heads)[:, :time]
        output = (output, shift)
    return (output, diagnostics) if return_diagnostics else output


def _compute_dtype(*arrays):
    """FP32 for BF16 and FP32 operands, as the scan; FP64 for FP64 operands (exact-arithmetic tests)."""
    return jnp.promote_types(jnp.result_type(*arrays), jnp.float32)


def _rounded_to(x, dtype):
    """``x`` rounded to ``dtype``'s precision and kept in x's dtype; ``x`` itself otherwise.

    The strips write every rounding to BF16 that may meet an upcast this way, so that it happens.
    With the default xla_allow_excess_precision, XLA GPU removes a conversion pair f32 -> bf16 ->
    f32 when the second consumes the first: a BF16 operand that the model rounded from FP32 math
    (QK RMSNorm, RoPE) would reach the strips' products unrounded, unlike the scan's BF16 loop
    operands, and the forward would differ from the backward's recomputation from the saved BF16
    value. reduce_precision, which XLA keeps, rounds exactly as the conversion when ``dtype``
    shares x's exponent range (BF16 and FP32), subnormals included; it is the identity on values
    already at that precision, and its transpose rounds cotangents the same way. Types with a
    narrower exponent range are left to the plain conversion.
    """
    source, target = jnp.finfo(x.dtype), jnp.finfo(dtype)
    if target.nmant >= source.nmant or target.nexp != source.nexp:
        return x
    return jax.lax.reduce_precision(x, exponent_bits=target.nexp, mantissa_bits=target.nmant)


def _exact_upcast(x, dtype):
    """``x`` in ``dtype``, explicitly kept at its own precision (see _rounded_to)."""
    return _rounded_to(x.astype(dtype), x.dtype)


def strip_dot_product_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    attention_degree: int | None = None,
    attention_normalization: bool = True,
    coefficients: jax.Array | None = None,
    quadratic_mode: str = "fixed",
    polynomial_coefficients: jax.Array | None = None,
    polynomial_square_factors: jax.Array | None = None,
    query_polynomial_coefficients: jax.Array | None = None,
    key_polynomial_factors: jax.Array | None = None,
    query_log_decay: jax.Array | None = None,
    query_decay_mode: str = "cumulative",
    query_gate_input: jax.Array | None = None,
    key_gate_input: jax.Array | None = None,
    gate_log_rate: jax.Array | None = None,
    spline_knots: tuple[float, ...] | None = None,
    spline_coefficients: jax.Array | None = None,
    query_spline_coefficients: jax.Array | None = None,
    score_bias_row_shift: jax.Array | None = None,
    score_bias_query_input: jax.Array | None = None,
    score_bias_key_input: jax.Array | None = None,
    score_bias_offset: jax.Array | None = None,
    score_bias_amplitude: jax.Array | None = None,
    score_transform: str = "identity",
    score_prefactor: str = "none",
    negative_score_branch: str = "none",
    score_mlp_amplitude: jax.Array | None = None,
    score_mlp_offset: jax.Array | None = None,
    score_mlp_slope: jax.Array | None = None,
    score_mlp_form: str = "kernel",
    score_mlp_output_bias: jax.Array | None = None,
    strip_size: int = STRIP_SIZE,
    exp_shift: str = "none",
    **denominators,
) -> jax.Array:
    """blocked_dot_product_attention's mathematics over causal query strips, for training.

    Every argument, kernel, normalization, and invalid-row rule is the scan's: each strip of
    queries [s, e) (the last may be shorter; one strip when T <= strip_size) evaluates the
    scan's per-block arithmetic, the same code, against the causal key prefix [0, e) alone.
    Each strip runs under ``jax.checkpoint``, so the backward recomputes it and no
    [strip x keys] intermediate outlives it. K, V, and the other per-key operands are
    converted once, before the strips, to the compute dtype (FP32 for BF16 or FP32 inputs,
    FP64 for FP64): autodiff sums their strips' cotangents there and rounds once to the input
    dtype, where the scan sums its blocks' in the input dtype (BF16 in training). Queries are
    converted per strip and saved in their own dtype, since dQ has no sum across strips. Every
    conversion of a BF16 operand, and of the output back to V's dtype, keeps its rounding
    explicitly (_rounded_to), which XLA GPU's excess-precision simplification would otherwise
    remove next to FP32 producers or consumers. The products therefore read the BF16 values,
    exact in FP32 (and TF32), with FP32 accumulation, in the forward and in the recomputation
    alike. Weights stay FP32.

    One intended difference: masked keys are never multiplied, so a nonfinite V entry
    poisons the rows from the start of its strip onward. The scan multiplies every key's V by
    each block's weights, and a masked zero weight times NaN or inf poisons every row.
    Sequence lengths are static. There are no diagnostics: ``blocked_backend_attention``
    takes them from blocked_dot_product_attention (forward only), as the fused kernels do.
    ``exp_shift="row_max"`` returns ``(output, m)`` as the scan does, the shifts in the compute dtype.
    """
    compute = _compute_dtype(q, k, v)
    m = _mechanism(
        q, k, v, compute, strip_size, "strip_size", attention_degree=attention_degree,
        attention_normalization=attention_normalization, coefficients=coefficients, quadratic_mode=quadratic_mode,
        polynomial_coefficients=polynomial_coefficients, polynomial_square_factors=polynomial_square_factors,
        query_polynomial_coefficients=query_polynomial_coefficients, key_polynomial_factors=key_polynomial_factors,
        query_log_decay=query_log_decay, query_decay_mode=query_decay_mode, query_gate_input=query_gate_input,
        key_gate_input=key_gate_input, gate_log_rate=gate_log_rate, spline_knots=spline_knots,
        spline_coefficients=spline_coefficients, query_spline_coefficients=query_spline_coefficients,
        score_bias_row_shift=score_bias_row_shift, score_bias_query_input=score_bias_query_input,
        score_bias_key_input=score_bias_key_input, score_bias_offset=score_bias_offset,
        score_bias_amplitude=score_bias_amplitude, score_transform=score_transform, score_prefactor=score_prefactor, negative_score_branch=negative_score_branch,
        score_mlp_amplitude=score_mlp_amplitude, score_mlp_offset=score_mlp_offset,
        score_mlp_slope=score_mlp_slope, score_mlp_form=score_mlp_form,
        score_mlp_output_bias=score_mlp_output_bias, exp_shift=exp_shift, **denominators,
    )
    time = q.shape[1]
    # The strips slice these full arrays inside their checkpoints, so the residuals each layer
    # keeps for its backward are these arrays alone, never a copy per strip. Every upcast keeps
    # its operand's rounding explicitly (_exact_upcast). Queries are upcast inside each strip,
    # so the saved queries keep their own dtype.
    operands = {"query": q, "k": _exact_upcast(k, compute), "v": _exact_upcast(v, compute)}
    if m.query_conditioned:
        operands["query_coefficients"] = _exact_upcast(query_polynomial_coefficients, compute)
        if m.key_conditioned:
            operands["key_factors"] = _exact_upcast(key_polynomial_factors, compute)
    if m.endpoint:
        operands["query_gate_input"] = _exact_upcast(query_gate_input, compute)
        operands["key_gate"] = jnp.swapaxes(_exact_upcast(key_gate_input, compute), 1, 2)[:, :, None, :]
        operands["gate_rate"] = jnp.exp(_exact_upcast(gate_log_rate[..., 0], compute))[None, :, None, None]
    elif m.decayed:
        operands["log_decay"] = _exact_upcast(query_log_decay, compute)
    if m.spline is not None and m.spline.query:
        # One fixed linear map per query and head, before the strips (as in the scan).
        operands["spline_pieces"] = to_pieces(_exact_upcast(query_spline_coefficients, compute),
                                              m.spline.knots, m.spline.degree, compute)
    if m.score_bias is not None:
        operands["score_bias_rows"] = _exact_upcast(
            score_bias_row_shift if m.score_bias == "row" else score_bias_query_input, compute)
        if m.score_bias == "pair":
            operands["score_bias_key"] = jnp.swapaxes(_exact_upcast(score_bias_key_input, compute), 1, 2)[:, :, None]
            operands["score_bias_head"] = (_exact_upcast(score_bias_offset, compute),
                                           _exact_upcast(score_bias_amplitude, compute))

    if m.score_mlp:
        operands["score_mlp_amplitude"] = _exact_upcast(score_mlp_amplitude, compute)
        operands["score_mlp_offset"] = _exact_upcast(score_mlp_offset, compute)

    def attend_strip(arrays, *, start, end):
        def prefix(name, axis=1):
            return None if name not in arrays else jax.lax.slice_in_dim(arrays[name], 0, end, axis=axis)

        output = _attend_block(
            m, _exact_upcast(arrays["query"][:, start:end], compute), start, lambda array: array[:, start:end],
            block_size=end - start, time=time, key_positions=jnp.arange(end), k=prefix("k"), v=prefix("v"),
            query_coefficients=arrays.get("query_coefficients"), key_factors=prefix("key_factors"),
            query_gate_input=arrays.get("query_gate_input"), key_gate=prefix("key_gate", axis=3),
            gate_log_rate=gate_log_rate, gate_rate=arrays.get("gate_rate"),
            query_log_decay=arrays.get("log_decay"), key_log_decay=prefix("log_decay"),
            compute=compute, output_dtype=compute, return_diagnostics=False,
            spline_pieces=arrays.get("spline_pieces"), score_bias_rows=arrays.get("score_bias_rows"),
            score_bias_key=prefix("score_bias_key", axis=3), score_bias_head=arrays.get("score_bias_head"),
            score_mlp_amplitude=arrays.get("score_mlp_amplitude"), score_mlp_offset=arrays.get("score_mlp_offset"),
        )
        shift = None
        if m.exp_shift == "row_max":
            output, shift = output
        # The block's conversion to V's dtype, rounded explicitly: a consumer that upcasts the
        # output (head RMSNorm) would otherwise let XLA drop it. A signed kernel's row with an
        # entry that overflows V's dtype is then poisoned, as in the block.
        output = _rounded_to(output, v.dtype).astype(v.dtype)
        if m.signed:
            output = jnp.where(jnp.all(jnp.isfinite(output), axis=-1, keepdims=True), output, jnp.nan)
        return output if shift is None else (output, shift)

    # prevent_cse stays True: unlike the scan's loop body, unrolled strips would otherwise let
    # XLA merge each recomputation with its forward and keep every strip's scores alive.
    outputs = [jax.checkpoint(partial(attend_strip, start=start, end=min(start + strip_size, time)))(operands)
               for start in range(0, time, strip_size)]
    if m.exp_shift == "row_max":
        return tuple(jnp.concatenate(parts, axis=1) for parts in zip(*outputs, strict=True))
    return jnp.concatenate(outputs, axis=1)


def blocked_backend_attention(q, k, v, *, implementation: str = "scan", return_diagnostics: bool = False,
                              **arguments):
    """Attention on the blocked backend with the recipe's implementation.

    ``"scan"`` is blocked_dot_product_attention, unchanged. ``"strips"`` takes the output from
    strip_dot_product_attention and any diagnostics from blocked_dot_product_attention,
    forward only, as the fused kernels do.
    """
    if implementation not in BLOCKED_IMPLEMENTATIONS:
        raise ValueError(f"Unknown blocked attention implementation: {implementation}")
    if implementation == "scan":
        return blocked_dot_product_attention(q, k, v, return_diagnostics=return_diagnostics, **arguments)
    output = strip_dot_product_attention(q, k, v, **arguments)
    if not return_diagnostics:
        return output
    _, diagnostics = blocked_dot_product_attention(q, k, v, return_diagnostics=True, **arguments)
    return output, diagnostics
