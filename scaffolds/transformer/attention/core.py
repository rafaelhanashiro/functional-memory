"""Complete attention operations on post-RoPE Q/K/V arrays.

Mechanisms consume [batch, time, heads, channels] arrays and return an array
with V's shape. They own score/kernel mathematics and backend dispatch; the
Transformer owns projections and model parameters. Dispatch uses static Python
configuration and disappears when JAX traces the training step.
"""

import jax


def attention_core(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    backend: str = "blocked",
    attention_degree: int | None = None,
    attention_normalization: bool = True,
    quadratic_mode: str = "fixed",
    coefficients: jax.Array | None = None,
    polynomial_coefficients: jax.Array | None = None,
    polynomial_square_factors: jax.Array | None = None,
    square_factor_input_power: int = 0,
    query_polynomial_coefficients: jax.Array | None = None,
    query_exp_gate: jax.Array | None = None,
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
    attention_coefficient_activation: str = "identity",
    score_mlp_amplitude: jax.Array | None = None,
    score_mlp_offset: jax.Array | None = None,
    score_mlp_slope: jax.Array | None = None,
    score_mlp_form: str = "kernel",
    score_mlp_output_bias: jax.Array | None = None,
    return_diagnostics: bool = False,
    dropout=None,
    deterministic: bool = True,
    rngs=None,
    weights_dtype=None,
    blocked_implementation: str = "scan",
    score_transform: str = "identity",
    score_prefactor: str = "none",
    exp_shift: str = "none",
    negative_score_branch: str = "none",
    negative_quartic_parameters: jax.Array | None = None,
    polynomial_shift: str = "none",
    **denominators,
):
    """Apply the mechanism selected by the existing flat model configuration.

    ``denominators`` holds at most one rational-kernel denominator array, named as in
    ``rational_polynomial.DENOMINATOR_KINDS``. ``blocked_implementation`` selects the blocked
    backend's execution ("scan" or "strips"; see ``backends.reference``); other backends ignore it.
    ``spline_knots`` with static ``spline_coefficients`` or ``query_spline_coefficients`` selects
    the B-spline score function (``spline``), which defines the kernel alone. The ``score_bias_*``
    operands (attention/score_bias.py: a row shift, or the query-key pair inputs with their offset
    and amplitude) shift each order r >= 1 of tanh query coefficients; every other kernel rejects them.
    ``score_transform`` (attention/score_transform.py) evaluates the tanh query polynomial or unnormalized
    static SoS at z = phi(s), without a forget gate, key factors or score biases, on the blocked backend or
    the Mosaic transformed query-polynomial kernels. ``square_factor_input_power=1`` supplies the static
    SoS prefactor z on softplus inputs; its factors retain even core degree attention_degree - 1.
    Parameter-free sigmoid/softplus attention uses this same operation with a constant FP32
    query-coefficient table [0, 1]; the "tanh" activation label selects the general polynomial
    operation and applies no activation to these already-effective coefficients. The exponential
    (softmax, or unnormalized, with or without a forget gate) takes any transform, and with
    ``score_prefactor`` (attention/pieces.py) the weight f(s) exp(phi(s)): on the blocked backend, and
    without decay on the fused unnormalized kernel. A per-query polynomial takes the prefactor, w = f(s) p(phi(s)),
    on the blocked backend (with anything else) and on the Mosaic transformed query-polynomial kernels (without
    key factors, decay or score biases; the transform may be the identity there). Every other mechanism and
    backend rejects a transform other than "identity" and a prefactor other than "none".
    The ``score_mlp_*`` arrays (projected unit
    amplitudes and offsets [batch,time,heads,J], slopes [heads,J]) select score-MLP attention.
    ``exp_shift="row_max"`` (the unnormalized exponential, with or without decay or score functions) shifts every
    logit by its causal row maximum m and returns ``(output, m)`` in place of the output, for head RMSNorm
    (attention/output_scaling.py); every other mechanism rejects it.
    """
    from scaffolds.transformer.attention.backends.reference import BLOCKED_IMPLEMENTATIONS
    from scaffolds.transformer.attention.rational_polynomial import DENOMINATOR_KINDS
    from scaffolds.transformer.attention.score_transform import validate as validate_transform

    unknown = set(denominators) - set(DENOMINATOR_KINDS)
    if unknown:
        raise TypeError(f"Unknown attention arguments: {sorted(unknown)}")
    if blocked_implementation not in BLOCKED_IMPLEMENTATIONS:
        raise ValueError(f"Unknown blocked attention implementation: {blocked_implementation}")
    score_bias = {name: value for name, value in (
        ("score_bias_row_shift", score_bias_row_shift), ("score_bias_query_input", score_bias_query_input),
        ("score_bias_key_input", score_bias_key_input), ("score_bias_offset", score_bias_offset),
        ("score_bias_amplitude", score_bias_amplitude)) if value is not None}
    # On the blocked backend a per-query polynomial from any nonlinear generator composes with score biases (below).
    blocked_query = (backend == "blocked" and query_polynomial_coefficients is not None
                     and attention_coefficient_activation != "identity")
    if score_bias and not blocked_query and (query_polynomial_coefficients is None or key_polynomial_factors is not None
                                             or attention_coefficient_activation != "tanh"):
        # No other kernel may ignore them: it would silently train the unshifted polynomial.
        raise ValueError("Per-degree score biases apply only to tanh query-coefficient polynomial attention")
    from scaffolds.transformer.attention.pieces import ScoreFunction

    # The historical calls are unchanged without a transform.
    transform = {} if validate_transform(score_transform) == "identity" else {"score_transform": score_transform}
    # The exponential's score functions f(s) exp(phi(s)): only a non-identity pair is passed on.
    exponential = (attention_degree is None and quadratic_mode == "fixed" and coefficients is None
                   and polynomial_coefficients is None and polynomial_square_factors is None
                   and query_polynomial_coefficients is None and key_polynomial_factors is None and not denominators
                   and spline_knots is None and spline_coefficients is None and query_spline_coefficients is None
                   and all(array is None for array in (score_mlp_amplitude, score_mlp_offset, score_mlp_slope,
                                                       score_mlp_output_bias)))
    functions = {} if ScoreFunction(score_transform, score_prefactor).identity else dict(
        score_transform=score_transform, score_prefactor=score_prefactor)
    from scaffolds.transformer.attention.pieces import EXP_SHIFTS

    if exp_shift not in EXP_SHIFTS:
        raise ValueError(f"Unknown exponential shift: {exp_shift!r}")
    # Only a shift is passed on, to the two routes of the unnormalized exponential below.
    shift = {} if exp_shift == "none" else {"exp_shift": exp_shift}
    if shift and (attention_normalization or not exponential):
        raise ValueError("The row-maximum shift applies to the unnormalized exponential alone")
    endpoint_operands = any(value is not None for value in (query_gate_input, key_gate_input, gate_log_rate))
    decay = query_log_decay is not None or endpoint_operands
    per_order = ((query_log_decay is not None and query_log_decay.ndim == 4)
                 or (query_gate_input is not None and query_gate_input.ndim == 4))
    if query_exp_gate is not None:
        from scaffolds.transformer.attention.even_gate_exp import DEGREES, even_gate_exp_attention

        if (attention_normalization or attention_degree not in DEGREES or query_polynomial_coefficients is None
                or query_polynomial_coefficients.shape[-1] != attention_degree + 1
                or coefficients is not None or polynomial_coefficients is not None or polynomial_square_factors is not None
                or key_polynomial_factors is not None or decay or score_bias or score_transform != "identity" or score_prefactor != "none"
                or any(value is not None for value in denominators.values()) or exp_shift != "none" or quadratic_mode != "fixed"
                or query_decay_mode != "cumulative" or square_factor_input_power or polynomial_shift != "none"
                or any(x is not None for x in (score_mlp_amplitude, score_mlp_offset, score_mlp_slope,
                                               score_mlp_output_bias, spline_knots, spline_coefficients,
                                               query_spline_coefficients))):
            raise ValueError(f"The query exp gate requires only even powers of degree {DEGREES} with query "
                             "coefficients")
        return even_gate_exp_attention(q, k, v, query_polynomial_coefficients, query_exp_gate,
                                       backend=backend, return_diagnostics=return_diagnostics)

    if polynomial_shift != "none":
        # The per-query polynomial in units of its row's largest power (attention/shifted_polynomial.py).
        from scaffolds.transformer.attention.pieces import POLYNOMIAL_SHIFTS
        from scaffolds.transformer.attention.shifted_polynomial import shifted_polynomial_attention

        if polynomial_shift not in POLYNOMIAL_SHIFTS:
            raise ValueError(f"Unknown polynomial shift: {polynomial_shift!r}")
        if (attention_normalization or attention_degree is None or query_polynomial_coefficients is None
                or query_polynomial_coefficients.shape[-1] != attention_degree + 1
                or coefficients is not None or polynomial_coefficients is not None or polynomial_square_factors is not None
                or key_polynomial_factors is not None or decay or score_bias
                or any(value is not None for value in denominators.values()) or exp_shift != "none"
                or quadratic_mode != "fixed" or query_decay_mode != "cumulative" or square_factor_input_power
                or any(x is not None for x in (score_mlp_amplitude, score_mlp_offset, score_mlp_slope,
                                               score_mlp_output_bias, spline_knots, spline_coefficients,
                                               query_spline_coefficients))):
            raise ValueError("The row-power shift evaluates a plain per-query polynomial alone")
        return shifted_polynomial_attention(q, k, v, query_polynomial_coefficients, transform=score_transform,
                                            prefactor=score_prefactor, backend=backend,
                                            return_diagnostics=return_diagnostics)
    # Composition (attention/pieces.py): on the blocked backend a per-query polynomial (static and fixed coefficients
    # arrive broadcast per query) takes key factors, any decay, score biases, a transform and a prefactor together.
    # Only combinations no specialized route below implements take this route, so every other call is unchanged.
    if negative_score_branch != "none":
        from scaffolds.transformer.attention.backends.reference import blocked_backend_attention
        from scaffolds.transformer.attention.split_score import BRANCHES, DENOMINATORS

        if (negative_score_branch not in BRANCHES or backend != "blocked" or attention_normalization
                or query_polynomial_coefficients is None or attention_degree != 8
                or query_polynomial_coefficients.shape[-1] != 9 or functions or decay or score_bias
                or key_polynomial_factors is not None or denominators):
            raise ValueError("Invalid split-score polynomial composition")
        if (negative_score_branch in DENOMINATORS) != (negative_quartic_parameters is not None):
            raise ValueError("A split reciprocal needs four denominator coordinates per query")
        packed = query_polynomial_coefficients
        if negative_quartic_parameters is not None:
            if negative_quartic_parameters.shape != (*packed.shape[:-1], 4):
                raise ValueError("Invalid query denominator shape")
            import jax.numpy as jnp
            packed = jnp.concatenate((packed, negative_quartic_parameters), axis=-1)
        result = blocked_backend_attention(
            q, k, v, implementation=blocked_implementation, attention_degree=attention_degree,
            attention_normalization=False, query_polynomial_coefficients=packed,
            negative_score_branch=negative_score_branch, return_diagnostics=return_diagnostics)
        if not return_diagnostics:
            return result
        from scaffolds.transformer.attention.input_dependent import coefficient_statistics

        output, diagnostics = result
        diagnostics.update(jax.lax.stop_gradient(coefficient_statistics(query_polynomial_coefficients)))
        return output, diagnostics
    combined = (score_prefactor != "none"
                or (score_transform != "identity" or score_bias) and attention_coefficient_activation != "tanh"
                or score_transform != "identity" and (key_polynomial_factors is not None or score_bias or decay)
                or score_bias and (key_polynomial_factors is not None or decay and not (endpoint_operands and per_order))
                or decay and key_polynomial_factors is not None)
    if (backend == "blocked" and query_polynomial_coefficients is not None and combined
            and attention_coefficient_activation != "identity" and not attention_normalization):
        from scaffolds.transformer.attention.backends.reference import blocked_backend_attention

        if query_polynomial_coefficients.shape[-1] != (attention_degree or 0) + 1:
            raise ValueError("Query coefficient count must match attention degree")
        operands = {name: value for name, value in (
            ("key_polynomial_factors", key_polynomial_factors), ("query_log_decay", query_log_decay),
            ("query_gate_input", query_gate_input), ("key_gate_input", key_gate_input),
            ("gate_log_rate", gate_log_rate)) if value is not None}
        return blocked_backend_attention(
            q, k, v, implementation=blocked_implementation, attention_degree=attention_degree,
            attention_normalization=False, query_polynomial_coefficients=query_polynomial_coefficients,
            query_decay_mode=query_decay_mode, score_transform=score_transform, score_prefactor=score_prefactor,
            return_diagnostics=return_diagnostics, **operands, **score_bias)
    # The Mosaic transformed query-polynomial kernels evaluate f(s) p(phi(s)) for a per-query polynomial (static and
    # fixed coefficients arrive broadcast per query) without key factors, decay or score biases; static SoS factors
    # reach the same kernels, or the blocked reference, as every query's equal coefficients.
    mosaic_prefactor = (backend == "mosaic" and query_polynomial_coefficients is not None
                        and key_polynomial_factors is None and not decay and not score_bias
                        and attention_coefficient_activation == "tanh" and not attention_normalization)
    static_sos_prefactor = (polynomial_square_factors is not None and not attention_normalization
                            and backend in ("blocked", "mosaic") and key_polynomial_factors is None
                            and not decay and not score_bias)
    if score_prefactor != "none" and not exponential and not mosaic_prefactor and not static_sos_prefactor:
        raise ValueError("A score prefactor applies to the exponential, on the blocked backend to a per-query "
                         "polynomial, or on the Mosaic transformed kernels to a per-query polynomial without key "
                         "factors, decay or score biases")
    # Only a non-"none" prefactor is passed on, so every other call is unchanged.
    prefactor = {} if score_prefactor == "none" or exponential else {"score_prefactor": score_prefactor}
    if exponential:
        transform = {}
    static_sos = polynomial_square_factors is not None and not attention_normalization
    if type(square_factor_input_power) is not int or square_factor_input_power not in (0, 1):
        raise ValueError("Square-factor input power must be the integer 0 or 1")
    if square_factor_input_power and (not static_sos or score_transform != "softplus"):
        raise ValueError("Square-factor input power requires unnormalized static SoS on softplus scores")
    if transform and not exponential and ((not static_sos and (query_polynomial_coefficients is None
                                          or attention_coefficient_activation != "tanh"))
                      or key_polynomial_factors is not None or score_bias or query_log_decay is not None
                      or any(value is not None for value in (query_gate_input, key_gate_input, gate_log_rate))):
        # No other kernel may ignore it: it would silently train the untransformed polynomial.
        raise ValueError("A score transform applies only to tanh query-coefficient or unnormalized static SoS "
                         "attention without a forget gate, key factors, or score biases")
    # The historical scan keeps every mechanism's established call; strips add the selection.
    strips = {} if blocked_implementation == "scan" else {"blocked_implementation": blocked_implementation}
    denominators = {name: array for name, array in denominators.items() if array is not None}
    if not isinstance(attention_normalization, bool):
        raise ValueError("attention_normalization must be a boolean")
    if spline_knots is not None or spline_coefficients is not None or query_spline_coefficients is not None:
        from scaffolds.transformer.attention.spline import spline_attention

        if (attention_normalization or quadratic_mode != "fixed" or coefficients is not None
                or polynomial_coefficients is not None or polynomial_square_factors is not None
                or query_polynomial_coefficients is not None or key_polynomial_factors is not None
                or query_log_decay is not None or query_decay_mode != "cumulative"
                or any(value is not None for value in (query_gate_input, key_gate_input, gate_log_rate))
                or denominators or any(value is not None for value in (
                    score_mlp_amplitude, score_mlp_offset, score_mlp_slope, score_mlp_output_bias))):
            raise ValueError("B-spline coefficients define an unnormalized kernel alone, without decay")
        return spline_attention(q, k, v, attention_degree=attention_degree, spline_knots=spline_knots,
                                spline_coefficients=spline_coefficients,
                                query_spline_coefficients=query_spline_coefficients, backend=backend,
                                return_diagnostics=return_diagnostics, blocked_implementation=blocked_implementation)
    score_mlp_arrays = (score_mlp_amplitude, score_mlp_offset, score_mlp_slope)
    if score_mlp_output_bias is not None or any(array is not None for array in score_mlp_arrays):
        from scaffolds.transformer.attention.score_mlp import score_mlp_attention

        if any(array is None for array in score_mlp_arrays):
            raise ValueError("A score MLP requires its unit amplitudes, offsets, and slopes")
        if (attention_normalization or attention_degree is not None or quadratic_mode != "fixed"
                or coefficients is not None or polynomial_coefficients is not None
                or polynomial_square_factors is not None or query_polynomial_coefficients is not None
                or key_polynomial_factors is not None or denominators
                or any(value is not None for value in (query_gate_input, key_gate_input, gate_log_rate))):
            raise ValueError("A score MLP defines an unnormalized kernel alone, without a degree or coefficients")
        if query_decay_mode != "cumulative":
            raise ValueError("A score MLP supports only the cumulative forget-gate decay")
        return score_mlp_attention(q, k, v, score_mlp_amplitude, score_mlp_offset, score_mlp_slope,
                                   form=score_mlp_form, log_decay=query_log_decay, backend=backend,
                                   output_bias=score_mlp_output_bias, blocked_implementation=blocked_implementation,
                                   return_diagnostics=return_diagnostics)
    if key_polynomial_factors is not None and query_polynomial_coefficients is None:
        raise ValueError("Key factors require query coefficients")
    if query_decay_mode not in ("cumulative", "query_distance"):
        raise ValueError(f"Unknown query decay mode: {query_decay_mode}")
    endpoint = any(value is not None for value in (query_gate_input, key_gate_input, gate_log_rate))
    if endpoint and (any(value is None for value in (query_gate_input, key_gate_input, gate_log_rate))
                     or query_log_decay is not None or query_decay_mode != "query_distance"):
        raise ValueError("Endpoint decay requires all three operands and query-distance mode without log decay")
    if query_decay_mode != "cumulative" and query_log_decay is None and not endpoint:
        raise ValueError("A query-distance decay mode requires query_log_decay")
    if (query_log_decay is not None or endpoint) and query_polynomial_coefficients is None:
        # Softmax and the unnormalized exponential add the decay to every score: L_t - L_i (the
        # Forgetting Transformer), or (t - i) log alpha_t in the query-distance mode, or with endpoint
        # operands (t - i) log alpha_ti, log alpha_ti = -exp(gate_log_rate) softplus(u_t + v_i).
        if (attention_degree is not None or quadratic_mode != "fixed" or coefficients is not None
                or polynomial_coefficients is not None or polynomial_square_factors is not None or denominators
                or key_polynomial_factors is not None):
            raise ValueError("The forget gate requires query coefficients, softmax, or the unnormalized exponential")
        if backend != "blocked":
            raise ValueError("Softmax and exponential attention with a forget gate run on the blocked backend")
        from scaffolds.transformer.attention.backends.reference import blocked_backend_attention

        decay = (dict(query_gate_input=query_gate_input, key_gate_input=key_gate_input, gate_log_rate=gate_log_rate)
                 if endpoint else dict(query_log_decay=query_log_decay))
        return blocked_backend_attention(q, k, v, implementation=blocked_implementation,
                                         attention_normalization=attention_normalization,
                                         query_decay_mode=query_decay_mode, return_diagnostics=return_diagnostics,
                                         **decay, **functions, **shift)
    if (query_log_decay is not None or endpoint) and key_polynomial_factors is not None:
        raise ValueError("The forget gate requires query coefficients without key factors")
    if query_polynomial_coefficients is not None:
        from scaffolds.transformer.attention.input_dependent import (
            query_key_polynomial_attention, query_linear_attention, query_polynomial_attention,
        )

        if (attention_normalization or attention_degree is None or attention_degree < 1 or quadratic_mode != "fixed"
                or coefficients is not None or polynomial_coefficients is not None
                or polynomial_square_factors is not None or denominators):
            raise ValueError("Query coefficients define an unnormalized polynomial kernel alone")
        if query_polynomial_coefficients.shape[-1] != attention_degree + 1:
            raise ValueError("Query coefficient count must match attention degree")
        if key_polynomial_factors is not None:
            if attention_coefficient_activation != "tanh":
                raise ValueError("Key factors require tanh query coefficients")
            return query_key_polynomial_attention(q, k, v, query_polynomial_coefficients, key_polynomial_factors,
                                                  backend=backend, return_diagnostics=return_diagnostics, **strips)
        if attention_coefficient_activation == "identity":
            if attention_degree != 1:
                raise ValueError("Identity query coefficients require degree-one attention")
            if query_log_decay is not None or endpoint:
                raise ValueError("The forget gate requires nonlinear query coefficients")
            return query_linear_attention(q, k, v, query_polynomial_coefficients, backend=backend,
                                          return_diagnostics=return_diagnostics, **strips)
        if attention_coefficient_activation not in ("tanh", "sigmoid", "pure_tanh", "affine_sigmoid"):
            raise ValueError("Unknown attention coefficient activation")
        return query_polynomial_attention(q, k, v, query_polynomial_coefficients, backend=backend,
                                          return_diagnostics=return_diagnostics, log_decay=query_log_decay,
                                          decay_mode=query_decay_mode, query_gate_input=query_gate_input,
                                          key_gate_input=key_gate_input, gate_log_rate=gate_log_rate,
                                          **score_bias, **strips, **transform, **prefactor)
    if not attention_normalization:
        from scaffolds.transformer.attention.unnormalized import unnormalized_attention

        if quadratic_mode != "fixed" or coefficients is not None:
            raise ValueError("Unnormalized attention requires the exponential or a fixed Taylor kernel")
        if denominators:
            raise ValueError("A rational kernel's denominator is its row sum; it requires normalized attention")
        if polynomial_square_factors is not None:
            from scaffolds.transformer.attention.nonnegative_polynomial import unnormalized_square_attention

            if polynomial_coefficients is not None:
                raise ValueError("Static SoS factors define the polynomial without direct coefficients")
            return unnormalized_square_attention(
                q, k, v, polynomial_square_factors, attention_degree=attention_degree,
                input_power=square_factor_input_power, score_transform=score_transform, backend=backend,
                return_diagnostics=return_diagnostics, blocked_implementation=blocked_implementation, **prefactor)
        return unnormalized_attention(
            q, k, v, attention_degree=attention_degree, backend=backend,
            return_diagnostics=return_diagnostics, polynomial_coefficients=polynomial_coefficients, **strips,
            **functions, **shift,
        )
    if polynomial_coefficients is not None or polynomial_square_factors is not None or denominators:
        from scaffolds.transformer.attention.learned_polynomial import normalized_learned_polynomial_attention

        if quadratic_mode != "fixed" or coefficients is not None:
            raise ValueError("Learned polynomial coefficients exclude the learned quadratic modes")
        return normalized_learned_polynomial_attention(
            q, k, v, attention_degree=attention_degree, polynomial_coefficients=polynomial_coefficients,
            polynomial_square_factors=polynomial_square_factors,
            backend=backend, return_diagnostics=return_diagnostics, **strips, **denominators,
        )
    if quadratic_mode != "fixed":
        from scaffolds.transformer.attention.learned_quadratic import learned_quadratic_attention

        if attention_degree != 2:
            raise ValueError("Learned quadratic attention requires degree=2")
        return learned_quadratic_attention(
            q, k, v, coefficients=coefficients, quadratic_mode=quadratic_mode,
            backend=backend, return_diagnostics=return_diagnostics, **strips,
        )
    if coefficients is not None:
        raise ValueError("Fixed attention does not accept learned coefficients")
    if attention_degree is not None:
        from scaffolds.transformer.attention.taylor import taylor_attention

        return taylor_attention(
            q, k, v, attention_degree=attention_degree, backend=backend,
            return_diagnostics=return_diagnostics, **strips,
        )
    if functions:
        # Softmax of f(s) exp(phi(s)): the blocked reference composition.
        if backend != "blocked":
            raise ValueError("Softmax with a score transform or prefactor runs on the blocked backend")
        from scaffolds.transformer.attention.backends.reference import blocked_backend_attention

        return blocked_backend_attention(q, k, v, implementation=blocked_implementation, attention_normalization=True,
                                         return_diagnostics=return_diagnostics, **functions)
    from scaffolds.transformer.attention.softmax import softmax_attention

    return softmax_attention(
        q, k, v, backend=backend, return_diagnostics=return_diagnostics,
        dropout=dropout, deterministic=deterministic, rngs=rngs,
        weights_dtype=weights_dtype, **strips,
    )
