"""Fixed-sample attention checks, separate from held-out loss evaluation."""
from __future__ import annotations

import hashlib
import math
from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from scaffolds.transformer.data.loaders import make_eval_iterator
from scaffolds.transformer.data.packed import manifest_fingerprint
from scaffolds.transformer.attention.b1 import BEA_MODES
from scaffolds.transformer.attention.backends.reference import QUERY_BLOCK_SIZE, STRIP_SIZE
from scaffolds.transformer.training.coefficient_release import coefficient_release
from scaffolds.transformer.training.numerics import (
    has_fixed_polynomial, has_fixed_square_factors, has_learned_polynomial, has_rational_kernel,
    has_score_mlp, has_sum_of_squares_kernel, is_odd_taylor, is_signed_kernel,
)


M0_PARAMETER_NOTE = (
    "Degree zero uses uniform causal-prefix averaging. Q/K parameters remain in the "
    "model and parameter count; their task-loss gradients are zero, but AdamW weight "
    "decay still updates them."
)
M0_UNNORMALIZED_PARAMETER_NOTE = M0_PARAMETER_NOTE.replace("averaging", "sums")
# Row sums of unnormalized kernels, and ratios formed from them, are measurements
# only. They may be zero or infinite while the attention output stays finite.
UNNORMALIZED_MEASUREMENTS = frozenset((
    "weight_sum_min", "weight_sum_max", "min_abs_weight_sum",
    "cancellation_ratio_max", "cancellation_ratio_mean",
))


def _initialization_text(model) -> str:
    """How the learned coefficients start, for formula strings."""
    initialization = getattr(model, "attention_coefficient_initialization", "taylor")
    from scaffolds.transformer.attention.parameters import coefficient_coordinates
    orders = coefficient_coordinates(model)
    if initialization == "taylor" and orders is not None:
        return f"1/r! for r in {list(orders)}; omitted orders fixed at zero"
    return "1/r!" if initialization == "taylor" else "linear attention (a_1 = 1, every other coefficient 0)"


def attention_identity(config) -> dict:
    if config.model.attention_mechanism == "gla":
        model = config.model
        identity = {
            "attention_mechanism": "gla",
            "attention_kernel": "gla",
            "attention_backend": model.attention_backend,
            "attention_backend_requested": getattr(config, "_attention_backend_request", model.attention_backend),
            "attention_implementation": ("chunked_gla_triton" if model.attention_backend == "fused"
                                         else "chunkwise_associative_scan"),
            "attention_formula": "S_t=diag(sigmoid(g_t)^(1/tau)) S_{t-1}+k_t v_t^T; y_t=q_t^T S_t",
            "attention_score_scale": "1",
            "attention_output_normalization": "per_head_rmsnorm_then_silu_output_gate",
            "gla_gate_rank": model.gla_gate_rank,
            "gla_gate_tau": model.gla_gate_tau,
            "gla_chunk_size": model.gla_chunk_size,
            "gla_inner_chunk_size": model.gla_inner_chunk_size,
            "gla_use_rope": model.gla_use_rope,
            "gla_state_elements_per_layer": model.num_heads * model.qk_head_dim * model.value_head_dim,
            "gla_initial_state": "zero_each_sequence",
            "gla_state_dtype": "float32",
            "gla_kernel_dot_precision": "ieee" if model.attention_backend == "fused" else None,
            "diagnostic_backend": model.attention_backend,
        }
        if hasattr(config, "_attention_backend_resume_request"):
            identity["attention_backend_resume_requested"] = config._attention_backend_resume_request
        return identity
    if config.model.attention_mechanism == "gated_deltanet":
        model = config.model
        independent = model.gdn_erase_mode == "independent"
        degree = model.gdn_polynomial_degree
        polynomial = degree > 1
        identity = {
            "attention_mechanism": "gated_deltanet",
            "attention_kernel": "gated_deltanet",
            "attention_backend": model.attention_backend,
            "attention_backend_requested": getattr(config, "_attention_backend_request", model.attention_backend),
            "attention_implementation": (("fla_chunk_independent_gated_delta_rule_triton" if independent
                                           else "fla_chunk_gated_delta_rule_triton") if model.attention_backend == "fused"
                                         else "token_recurrence_reference"),
            "attention_formula": (("S_t=a_t S_{t-1}+k_t (b_t v_t-lambda_t a_t S_{t-1}^T k_t)^T; "
                                   "lambda_t=sigmoid(W_lambda x); " if independent else
                                   "S_t=a_t S_{t-1}+b_t k_t (v_t-a_t S_{t-1}^T k_t)^T; ") +
                                  "o_t=S_t^T q_t/sqrt(d_k); "
                                  "q,k L2-normalized after short conv+SiLU; a_t=exp(-exp(A_log) softplus(W_a x+dt_bias)); "
                                  f"b_t={model.gdn_write_activation}(W_b x)"),
            "attention_score_scale": "1/sqrt(d_k)",
            "attention_output_normalization": "per_head_rmsnorm_times_silu_output_gate",
            "gdn_conv_size": model.gdn_conv_size,
            "gdn_erase_mode": model.gdn_erase_mode,
            "gdn_polynomial_degree": model.gdn_polynomial_degree,
            "gdn_linear_write_activation": model.gdn_write_activation,
            "gdn_write_initialization": {
                1: f"{model.gdn_write_activation}_write_projection",
                2: "zero_constant_and_quadratic_projections",
                3: "zero_constant_quadratic_and_cubic_projections",
            }[degree],
            "gdn_erase_initialization": "copy_write_projection" if independent else "shared_write_gate",
            "gdn_state_elements_per_layer": model.num_heads * model.qk_head_dim * model.value_head_dim,
            "gdn_initial_state": "zero_each_sequence",
            "gdn_kernel_source": ("flash-linear-attention chunk_gated_delta_rule with local independent-gate WY kernels"
                                  if independent else "flash-linear-attention chunk_gated_delta_rule (pinned in the scaffold lock)"),
            "gdn_chunk_size": 64 if model.attention_backend == "fused" else None,
            "diagnostic_backend": model.attention_backend,
        }
        if polynomial:
            write_formulas = ", ".join(
                f"beta_1={model.gdn_write_activation}(W_b x)" if r == 1 else f"beta_{r}=tanh(W_{r} x)"
                for r in range(degree + 1))
            identity.update({
                "attention_degree": degree,
                "attention_implementation": ("transported_score_polynomial_gated_delta_rule_triton"
                                             if model.attention_backend == "fused" else "tensor_recurrence_reference"),
                "attention_formula": (
                    f"F_t(q)=a_t F_{{t-1}}(P_t q)+v_t sum_{{r=0}}^{degree} beta_{{t,r}}<q,k_t>^r; "
                    "P_t=I-lambda_t k_t k_t^T in original key space; "
                    f"{write_formulas}; "
                    "lambda_t=sigmoid(W_lambda x); o_t=F_t(q_t)/sqrt(d_k); "
                    "q,k L2-normalized after short conv+SiLU; "
                    "a_t=exp(-exp(A_log) softplus(W_a x+dt_bias)); one decay shared by all degrees"
                ),
                "attention_score_scale": "1 (global 1/sqrt(d_k) applied to polynomial read)",
                "gdn_write_activation": [model.gdn_write_activation if r == 1 else "tanh" for r in range(degree + 1)],
                "gdn_query_transport_space": "original_key_space",
                "gdn_state_elements_per_layer": (model.num_heads * model.value_head_dim
                                                  * sum(model.qk_head_dim ** r for r in range(degree + 1))),
                "gdn_kernel_source": f"local transported-score {'quadratic' if degree == 2 else 'cubic'} GDN kernels",
                "gdn_chunk_size": 64 if model.attention_backend == "fused" else None,
            })
            if model.attention_backend == "fused":
                from scaffolds.transformer.attention.backends.polynomial_gdn import (
                    resolve_polynomial_gdn_min_ctas, resolve_polynomial_gdn_options,
                )

                precision, num_warps = resolve_polynomial_gdn_options()
                identity.update(gdn_value_precision=precision, gdn_num_warps=num_warps,
                                gdn_min_ctas_per_sm=resolve_polynomial_gdn_min_ctas(),
                                gdn_transport_dot_precision="tf32x3")
        return identity
    degree = config.model.attention_degree
    mode = config.model.quadratic_mode
    normalized = config.model.attention_normalization
    learned_polynomial = has_learned_polynomial(config.model)
    conditioning = config.model.attention_coefficient_conditioning
    query_conditioned = conditioning in ("query", "query_key")
    key_conditioned = conditioning == "query_key"
    activation = config.model.attention_coefficient_activation
    # Affine generators b + a*f(x W) (tanh, affine_sigmoid); pure ones f(x W) (sigmoid, pure_tanh).
    query_tanh = query_conditioned and activation in ("tanh", "affine_sigmoid")
    query_sigmoid = query_conditioned and activation in ("sigmoid", "pure_tanh")
    feature = "sigmoid" if activation in ("sigmoid", "affine_sigmoid") else "tanh"
    coefficient_gate = getattr(config.model, "attention_coefficient_gate", "none")
    forget_gate = getattr(config.model, "attention_forget_gate", False)
    gate_mode = getattr(config.model, "attention_forget_gate_mode", "cumulative")
    forget_gate_form = getattr(config.model, "attention_forget_gate_form", "input")
    # ALiBi's slopes held fixed: the constant form without a trainable parameter.
    fixed_rate = (forget_gate_form == "constant"
                  and getattr(config.model, "attention_forget_gate_constant_rate", "learned") == "fixed")
    gate_conditioning = getattr(config.model, "attention_forget_gate_conditioning", "query")
    gate_rate_activation = getattr(config.model, "attention_forget_gate_rate_activation", "softplus")
    gate_per_order = getattr(config.model, "attention_forget_gate_per_order", False)
    rational = has_rational_kernel(config.model)
    fixed_polynomial = has_fixed_polynomial(config.model)
    fixed_square_factors = has_fixed_square_factors(config.model)
    sharing = config.model.attention_coefficient_sharing
    initialized = _initialization_text(config.model)
    spline = getattr(config.model, "attention_kernel_basis", "polynomial") == "bspline"
    identity = {
        "attention_degree": degree,
        "attention_normalization": normalized,
        "attention_kernel": (("exp_unnormalized" if degree is None else
                              "learned_polynomial_unnormalized" if learned_polynomial else "taylor_unnormalized")
                             if not normalized else
                             "learned_quadratic" if mode != "fixed" else
                             "fixed_polynomial_sum_of_squares" if fixed_square_factors else
                             "learned_polynomial_sum_of_squares" if has_sum_of_squares_kernel(config.model) else
                             "learned_polynomial_rational" if rational else
                             "learned_polynomial" if learned_polynomial else
                             "softmax" if degree is None else "taylor"),
        "attention_backend": config.model.attention_backend,
        "attention_backend_requested": getattr(config, "_attention_backend_request", config.model.attention_backend),
        "attention_implementation": config.model.attention_backend,
        "query_block_size": QUERY_BLOCK_SIZE,
        "m0_qk_parameter_note": (None if degree != 0 else M0_PARAMETER_NOTE if normalized
                                 else M0_UNNORMALIZED_PARAMETER_NOTE),
    }
    if not normalized:
        formula = ("causal_exp(QK^T / sqrt(d_k)) V" if degree is None else
                   f"causal_p_{degree}(QK^T / sqrt(d_k)) V, p(x) = sum_(r<={degree}) c_r x^r, "
                   f"learned c ({sharing}) initialized at {initialized}"
                   if learned_polynomial else
                   f"causal_p_{degree}(QK^T / sqrt(d_k)) V, p_m(x) = sum_(n<=m) x^n / n!")
        identity.update(attention_formula=formula,
                        attention_score_scale="1/sqrt(d_k)", attention_output_normalization=False)
    elif fixed_square_factors:
        identity.update(
            attention_formula=(f"causal_p_{degree}(QK^T / sqrt(d_k)) V / rowsum, "
                               f"p(x) = q1(x)^2 + q2(x)^2, fixed factors, "
                               f"deg q1 = {degree // 2}, deg q2 = {degree // 2 - 1}"),
            attention_score_scale="1/sqrt(d_k)", attention_output_normalization="positive_row_sum",
            attention_coefficients="fixed", attention_fixed_square_factors=list(config.model.attention_fixed_square_factors),
            attention_coefficient_parameterization="sum_of_squares",
            attention_coefficient_sharing="global", attention_coefficient_count=0,
        )
    elif has_sum_of_squares_kernel(config.model):
        identity.update(
            attention_formula=(f"causal_p_{degree}(QK^T / sqrt(d_k)) V / rowsum, p(x) = q1(x)^2 + q2(x)^2, "
                               f"deg q1 = {degree // 2}, deg q2 = {degree // 2 - 1}, learned "
                               f"({config.model.attention_coefficient_sharing}) and initialized so p = T_{degree}"),
            attention_score_scale="1/sqrt(d_k)", attention_output_normalization="positive_row_sum")
    elif rational:
        from scaffolds.transformer.attention.rational_polynomial import (
            LINEAR_START_SQUARE_FACTOR, denominator_constant, denominator_degree, denominator_parameterization,
        )

        denominator, form = denominator_degree(config.model), denominator_parameterization(config.model)
        constant = denominator_constant(config.model)
        half = denominator // 2
        if form == "direct" and constant == "fixed":
            denominator_formula = f"q(x) = 1 + sum_(1<=r<={denominator}) b_r x^r, learned a, b"
        elif form == "direct":
            denominator_formula = f"q(x) = sum_(r<={denominator}) b_r x^r, learned a, b including b_0"
        elif constant == "fixed":
            denominator_formula = (f"q(x) = (1 + sum_(1<=r<={half}) u_r x^r)^2 "
                                   f"+ (sum_(1<=r<={half}) w_r x^r)^2, learned a, u, w")
        else:
            denominator_formula = (f"q(x) = (sum_(r<={half}) q1_r x^r)^2 + (sum_(r<={half - 1}) q2_r x^r)^2, "
                                   f"learned a, q1, q2")
        start = initialized
        if config.model.attention_coefficient_initialization == "linear" and form == "sum_of_squares":
            start += (f", except w_1 = {LINEAR_START_SQUARE_FACTOR:g}" if constant == "fixed"
                      else ", denominator q1_0 = q2_0 = 1/sqrt(2)")
        identity.update(
            attention_formula=(f"causal_p_{degree}(s) V / sum_j q_{denominator}(s_j), s = QK^T / sqrt(d_k), "
                               f"p(x) = sum_(r<={degree}) a_r x^r, {denominator_formula} ({sharing}) "
                               f"initialized at {start}"),
            attention_score_scale="1/sqrt(d_k)",
            attention_output_normalization=("signed_denominator_row_sum" if form == "direct"
                                            else "nonnegative_denominator_row_sum"),
            attention_denominator_degree=denominator, attention_denominator_parameterization=form,
            attention_denominator_constant=constant)
    elif learned_polynomial:
        identity.update(
            attention_formula=(f"causal_p_{degree}(QK^T / sqrt(d_k)) V / rowsum, p(x) = sum_(r<={degree}) c_r x^r, "
                               f"learned c ({sharing}) initialized at {initialized}"),
            attention_score_scale="1/sqrt(d_k)", attention_output_normalization="signed_row_sum")
    if fixed_polynomial:
        identity.update(
            attention_kernel="fixed_polynomial" if normalized else "fixed_polynomial_unnormalized",
            attention_formula=(f"causal_p_{degree}(QK^T / sqrt(d_k)) V"
                               + (" / rowsum" if normalized else "")
                               + f", p(x) = sum_(r<={degree}) c_r x^r, fixed c"),
            attention_score_scale="1/sqrt(d_k)",
            attention_output_normalization="signed_row_sum" if normalized else False,
            attention_coefficients="fixed",
            attention_fixed_coefficients=list(config.model.attention_fixed_coefficients),
            attention_coefficient_parameterization="direct",
            attention_coefficient_sharing="global",
            attention_coefficient_count=0,
        )
    if has_score_mlp(config.model):
        identity.update(score_mlp_identity(config.model))
    if hasattr(config, "_attention_backend_resume_request"):
        identity["attention_backend_resume_requested"] = config._attention_backend_resume_request
    if getattr(config.model, "attention_coefficient_scale", "none") != "none":
        identity.update(
            attention_coefficient_scale=config.model.attention_coefficient_scale,
            attention_coefficient_scale_formula=(
                "stored c~_r (static coefficients or query bias b) start at r! times the represented "
                "value; attention uses c_r = c~_r / r!"))
    if is_signed_kernel(config.model):
        identity["attention_signed"] = True
    if learned_polynomial and not spline:
        optim = getattr(config, "optim", None)
        penalty = getattr(optim, "coefficient_penalty", 0.0)
        penalize_denominator = rational and getattr(optim, "coefficient_penalty_denominator", True)
        if rational:
            from scaffolds.transformer.attention.rational_polynomial import denominator_constant, denominator_degree

            per_polynomial = degree + 1 + denominator_degree(config.model) + (denominator_constant(config.model) == "learned")
        elif config.model.attention_coefficient_sigmoid_bias_initial != "none":
            orders = config.model.attention_coefficient_orders
            count = len(orders) if orders else degree + 1
            per_polynomial = (count + int(config.model.attention_coefficient_exp_gate)) * (config.model.hidden_size + 1)
        elif config.model.attention_coefficient_orders is not None:
            per_polynomial = len(config.model.attention_coefficient_orders) * (
                config.model.hidden_size + 2 + int(config.model.attention_coefficient_tanh_bias)
                if query_conditioned else 1)
        elif query_sigmoid:
            features = config.model.attention_coefficient_feature_count or degree + 1
            per_polynomial = features * config.model.hidden_size + (
                (degree + 1) * features if config.model.attention_coefficient_readout == "dense" else 0) + (
                features if config.model.attention_coefficient_tanh_bias else 0)
        else:
            per_polynomial = (degree + 1) * (
                config.model.hidden_size + 1 + int(query_tanh)
                + int(query_tanh and config.model.attention_coefficient_tanh_bias)
                + (config.model.hidden_size + 1 if key_conditioned else 0)
                + (config.model.hidden_size + 1 if coefficient_gate == "sigmoid" else 0)
                + (config.model.hidden_size + 2 if coefficient_gate == "gdn" else 0)
                if query_conditioned else 1)
        identity.update({
            "attention_coefficients": "learned",
            "attention_coefficient_parameterization": config.model.attention_coefficient_parameterization,
            "attention_coefficient_initialization": getattr(config.model, "attention_coefficient_initialization", "taylor"),
            "attention_coefficient_sharing": sharing,
            "attention_coefficient_count": per_polynomial * (
                1 if sharing == "global" else config.model.num_layers * config.model.num_heads),
            "coefficient_penalty": penalty,
        })
        if config.model.attention_coefficient_orders is not None:
            identity["attention_coefficient_orders"] = list(config.model.attention_coefficient_orders)
        if rational:
            identity["coefficient_penalty_denominator"] = penalize_denominator
        if penalty:
            identity["coefficient_penalty_formula"] = (
                "training loss = NLL + coefficient_penalty * sum over polynomials of "
                "a_0^2 + sum_(r>=2) r^2 a_r^2" + (" + sum_(r>=1) r^2 b_r^2" if penalize_denominator else "")
                + "; a_1 unpenalized" + ("; denominator unpenalized" if rational and not penalize_denominator else "")
                + "; validation loss and recorded NLL exclude it")
    if spline:
        identity.update(spline_identity(config.model))
    if query_conditioned and not spline:
        amplitude = config.model.attention_coefficient_amplitude_initial
        spread = config.model.attention_coefficient_projection_initial_std
        inner_bias = (query_tanh or query_sigmoid) and config.model.attention_coefficient_tanh_bias
        tanh_start = (f"W initially N(0, {spread:g}^2) per entry" if spread else "W initially zero") + (
            f", a initially {amplitude:g}" if amplitude != 1.0 else ", a initially 1") + (
            f", beta initially {config.model.attention_coefficient_tanh_bias_initial:.9g}" if inner_bias else "")
        amplitude_scale = (config.model.attention_coefficient_amplitude_scale
                           if query_tanh or query_sigmoid else "none")
        tanh_formula = (f"c(x_t) = b + (a/r!)*{feature}(x_t W" if amplitude_scale == "factorial"
                        else f"c(x_t) = b + a*{feature}(x_t W") + (" + beta)" if inner_bias else ")")
        if config.model.attention_coefficient_readout == "dense":
            readout_scale = config.model.attention_coefficient_readout_scale
            tanh_formula = (f"c_r(x_t) = b_r + sum_j (V_rj/r!)*{feature}(x_t W_j" if amplitude_scale == "factorial"
                            else f"c_r(x_t) = b_r + sum_j V_rj*{feature}(x_t W_j") + (
                                " + beta_j)" if inner_bias else ")")
            if readout_scale != 1.0:
                tanh_formula = tanh_formula.replace("b_r + sum_j", f"b_r + {readout_scale:.9g} * sum_j")
            features = config.model.attention_coefficient_feature_count or config.model.attention_degree + 1
            tanh_formula += f", j = 1..{features}"
            tanh_start = (tanh_start.replace("a initially", "V initially diagonal with entries")
                          if features == config.model.attention_degree + 1
                          else tanh_start.replace("a initially 0", "V initially zero"))
            identity["attention_coefficient_readout"] = "dense"
            identity["attention_coefficient_feature_count"] = features
            if readout_scale != 1.0:
                identity["attention_coefficient_readout_scale"] = readout_scale
        if query_sigmoid:
            dense = config.model.attention_coefficient_readout == "dense"
            factorial = "/r!" if amplitude_scale == "factorial" else ""
            tanh_formula = (f"c_r(x_t) = sum_j (V_rj{factorial})*{feature}(x_t W_j), j = 1..{features}" if dense
                            else f"c_r(x_t) = {feature}(x_t W_r + beta_r){factorial}" if inner_bias
                            else f"c_r(x_t) = {feature}(x_t W_r){factorial}")
            if dense and readout_scale != 1.0:
                tanh_formula = tanh_formula.replace("= sum_j", f"= {readout_scale:.9g} * sum_j")
            tanh_start = (f"W initially N(0, {spread:g}^2) per entry" if spread else "W initially zero") + (
                ", V initially the identity" if dense else "") + (
                f", beta initially {config.model.attention_coefficient_tanh_bias_initial:.9g}" if inner_bias else "")
            bias_initial = config.model.attention_coefficient_sigmoid_bias_initial
            if bias_initial != "none":
                tanh_formula = "c_r(x_t) = sigmoid(x_t W_r + b_r)"
                tanh_start += ", b_r initially " + ("0" if bias_initial == "zero" else "logit(1/r!)")
                identity["attention_coefficient_sigmoid_bias_initial"] = bias_initial
        identity.update(
            attention_kernel="query_key_polynomial_unnormalized" if key_conditioned else "query_polynomial_unnormalized",
            attention_coefficient_conditioning=conditioning,
            attention_coefficient_activation=config.model.attention_coefficient_activation,
            attention_coefficient_input="pre_attention_rmsnorm_activation",
            attention_coefficient_projection_dtype="float32",
            **({"attention_coefficient_amplitude_initial": amplitude,
                "attention_coefficient_projection_initial_std": spread} if (amplitude, spread) != (1.0, 0.0) else {}),
            **({"attention_coefficient_tanh_bias": True} if inner_bias else {}),
            **({"attention_coefficient_tanh_bias_initial": config.model.attention_coefficient_tanh_bias_initial}
               if inner_bias and config.model.attention_coefficient_tanh_bias_initial else {}),
            **({"attention_coefficient_gate": coefficient_gate} if coefficient_gate != "none" else {}),
            **({"attention_coefficient_amplitude_scale": amplitude_scale} if amplitude_scale != "none" else {}),
            **({"attention_coefficient_kernel_weight_decay": True}
               if config.model.attention_coefficient_kernel_weight_decay else {}),
            **({"attention_forget_gate": True,
                "attention_forget_gate_mode": gate_mode,
                **({"attention_forget_gate_form": forget_gate_form} if forget_gate_form != "input" else {}),
                **({"attention_forget_gate_constant_rate": "fixed"} if fixed_rate else {}),
                **({"attention_forget_gate_conditioning": gate_conditioning} if gate_conditioning != "query" else {}),
                **({"attention_forget_gate_rate_activation": gate_rate_activation} if gate_rate_activation != "softplus" else {}),
                "forget_gate_parameter_count": (0 if fixed_rate else 1 if forget_gate_form == "constant" else
                                                config.model.hidden_size + 1 if forget_gate_form == "sigmoid" else
                                                (2 if gate_conditioning == "query_key" else 1) * config.model.hidden_size + 2)
                * config.model.num_layers * config.model.num_heads} if forget_gate else {}),
            attention_formula=((f"sum_(i<=t) sum_(r<={degree}) c_r(x_t) f_r(x_i) s_ti^r v_i" if key_conditioned
                                else f"sum_(i<=t) sum_(r<={degree}) 2 g_r(x_t) c_r(x_t) s_ti^r v_i"
                                if coefficient_gate == "sigmoid"
                                else f"sum_(i<=t) sum_(r<={degree}) alpha_r(x_t) c_r(x_t) s_ti^r v_i"
                                if coefficient_gate == "gdn"
                                else "sum_(i<=t) (g_exp(x_t) exp(s_ti) + sum_r c_r(x_t) s_ti^r) v_i"
                                if config.model.attention_coefficient_exp_gate
                                else f"sum_(i<=t) sum_(r<={degree}) c_r(x_t) s_ti^r v_i")
                               + ", s_ti = Q_t K_i^T / sqrt(d_k); "
                               + (f"{tanh_formula} per layer/head, {tanh_start}, b_r initially 1/r!; " if query_tanh
                                  else f"{tanh_formula} per layer/head, {tanh_start}; " if query_sigmoid
                                  else "c(x_t) = x_t W + b per layer/head, W initially zero, b initially (1,1); ")
                               + ("g_r(x_t) = sigmoid(x_t U_r + beta_r) per layer/head/order, U and beta initially 0, "
                                  "so 2 g_r is 1 at initialization and ranges over (0, 2); "
                                  if coefficient_gate == "sigmoid" else
                                  "alpha_r(x_t) = exp(-exp(A_log_r) softplus(x_t w_r + dt_bias_r)) per "
                                  "layer/head/order, with Gated DeltaNet's initialization drawn once per layer/head "
                                  "and copied to every order, so all orders share alpha at initialization; "
                                  if coefficient_gate == "gdn" else "")
                               + ("f(x_i) = 1 + a_k*tanh(x_i W_k) per layer/head, W_k drawn like W and a_k starting "
                                  "like a; x_t and x_i are the key and query tokens' activations"
                                  if key_conditioned else "x_t is the activation")
                               + " after the block input RMSNorm"
                               + (f"; retained orders {list(config.model.attention_coefficient_orders)}, "
                                  "omitted orders fixed at zero" if config.model.attention_coefficient_orders is not None else "")
                               + (("; each weight is multiplied by exp(-m_h (t - i)), " + FIXED_ALIBI_TEXT
                                   if fixed_rate else
                                   "; each weight is multiplied by exp(-exp(A_log) (t - i)) per layer/head, "
                                   "A_log starting at ALiBi's log slopes" if forget_gate_form == "constant" else
                                   ("; each weight is multiplied by exp((t-i) log alpha_t), log alpha_t = "
                                    if gate_mode == "query_distance" else
                                    "; each weight is multiplied by prod_(j=i+1..t) alpha_j, log alpha_t = ")
                                   + (SIGMOID_GATE_TEXT if forget_gate_form == "sigmoid" else
                                      "-exp(A_log) softplus(x_t w_alpha + dt_bias) per layer/head, with Gated "
                                      "DeltaNet's initialization")) if forget_gate else "")),
        )
    input_free_gate = forget_gate and gate_conditioning == "none"
    if input_free_gate:
        # Learned static coefficients with the input-free query-distance gate (one rate per layer/head).
        identity.update(
            attention_forget_gate=True,
            attention_forget_gate_mode=gate_mode,
            attention_forget_gate_conditioning="none",
            forget_gate_parameter_count=2 * config.model.num_layers * config.model.num_heads,
            attention_formula=(f"sum_(i<=t) sum_(r<={degree}) c_r s_ti^r exp(-(t-i) lambda) v_i, "
                               f"s_ti = Q_t K_i^T / sqrt(d_k); learned c ({sharing}) initialized at {initialized}; "
                               "lambda = exp(A_log) softplus(dt_bias) per layer/head, read from no token, with Gated "
                               "DeltaNet's initialization"),
        )
    static_cumulative_gate = (forget_gate and gate_conditioning == "query" and gate_mode == "cumulative"
                              and forget_gate_form == "input" and not gate_per_order and not query_conditioned
                              and has_learned_polynomial(config.model))
    if static_cumulative_gate:
        # Learned static coefficients with the shared cumulative input gate (static FoX): only the gate reads x_t.
        identity.update(
            attention_forget_gate=True,
            attention_forget_gate_mode=gate_mode,
            forget_gate_parameter_count=(config.model.hidden_size + 2) * config.model.num_layers * config.model.num_heads,
            attention_formula=(f"sum_(i<=t) prod_(j=i+1..t) alpha_j sum_(r<={degree}) c_r s_ti^r v_i, "
                               f"s_ti = Q_t K_i^T / sqrt(d_k); learned static c ({sharing}) initialized at {initialized}; "
                               "log alpha_t = -exp(A_log) softplus(x_t w_alpha + dt_bias) per layer/head, with Gated "
                               "DeltaNet's initialization; x_t is the activation after the block input RMSNorm"),
        )
    static_query_key_gate = forget_gate and gate_conditioning == "query_key" and has_learned_polynomial(config.model)
    if static_query_key_gate:
        # Learned static coefficients with the per-order query-key gate: only the rates read tokens.
        identity.update(
            attention_forget_gate=True,
            attention_forget_gate_mode=gate_mode,
            attention_forget_gate_conditioning="query_key",
            forget_gate_parameter_count=((2 * config.model.hidden_size + 2)
                                         * config.model.num_layers * config.model.num_heads),
        )
    if gate_per_order:
        identity["attention_forget_gate_per_order"] = True
        identity["forget_gate_parameter_count"] *= degree + 1
        identity["attention_formula"] = (
            f"sum_(i<=t) sum_(r=0..{degree}) c_r s_ti^r exp(-(t-i) lambda_r) v_i; lambda_r = exp(A_log_r) "
            f"softplus(dt_bias_r), read from no token; learned c ({sharing}) initialized at {initialized}; "
            "s_ti = Q_t K_i^T / sqrt(d_k); independent gates per layer/head/order, initialized by duplicating "
            "the shared gate" if input_free_gate else
            f"sum_(i<=t) sum_(r=0..{degree}) c_r s_ti^r exp(-(t-i) lambda_tir) v_i; lambda_tir = exp(A_log_r) "
            f"softplus(x_t w_query_r + x_i w_key_r + dt_bias_r); learned c ({sharing}) initialized at {initialized}; "
            "s_ti = Q_t K_i^T / sqrt(d_k); independent gates per layer/head/order, initialized by duplicating "
            "the shared gate; x is the pre-attention RMSNorm activation" if static_query_key_gate else (
                # Each order's own cumulative decay, prod_(j=i+1..t) alpha_jr = exp(L_tr - L_ir).
                f"sum_(i<=t) sum_(r=0..{degree}) c_r(x_t) s_ti^r prod_(j=i+1..t) alpha_jr v_i; "
                "log alpha_tr = -exp(A_log_r) softplus(x_t w_alpha_r + dt_bias_r)"
                if gate_mode == "cumulative" else
                f"sum_(i<=t) sum_(r=0..{degree}) c_r(x_t) s_ti^r exp(-(t-i) lambda_tir) v_i; "
                "lambda_tir = exp(A_log_r) softplus(x_t w_query_r + "
                + ("x_i w_key_r + " if gate_conditioning == "query_key" else "")
                + "dt_bias_r)") + (
                "; c_r uses the configured query-only coefficient generator and factorial scales; "
                "s_ti = Q_t K_i^T / sqrt(d_k); independent gates per layer/head/order, initialized "
                "by duplicating the shared gate; x is the pre-attention RMSNorm activation"))
    if (forget_gate and not query_conditioned and not input_free_gate and not static_query_key_gate
            and not static_cumulative_gate and not has_score_mlp(config.model)):
        # Softmax and the unnormalized exponential: the cumulative decay of the input-dependent gate
        # joins every score (the Forgetting Transformer), with the Gated DeltaNet (input) or the
        # original sigmoid gate, or the constant form, ALiBi's bias with learned or fixed slopes; or,
        # in the query-distance mode, (t - i) log alpha_t of the input gate, or with query_key
        # conditioning (t - i) log alpha_ti, the pair's rate reading both tokens.
        sigmoid_gate = forget_gate_form == "sigmoid"
        constant = forget_gate_form == "constant"
        endpoint = gate_conditioning == "query_key"
        identity.update(
            attention_forget_gate=True,
            attention_forget_gate_mode=gate_mode,
            **({"attention_forget_gate_form": forget_gate_form} if forget_gate_form != "input" else {}),
            **({"attention_forget_gate_constant_rate": "fixed"} if fixed_rate else {}),
            **({"attention_forget_gate_conditioning": gate_conditioning} if endpoint else {}),
            forget_gate_parameter_count=(0 if fixed_rate else 1 if constant else
                                         (2 if endpoint else 1) * config.model.hidden_size + (1 if sigmoid_gate else 2))
            * config.model.num_layers * config.model.num_heads,
            attention_formula=(("causal_softmax" if normalized else "causal_exp")
                               + "(QK^T / sqrt(d_k) + D) V, D_ti = "
                               + ("-m_h (t - i), " + FIXED_ALIBI_TEXT if fixed_rate else
                                  "-exp(A_log) (t - i) per layer/head, A_log starting at ALiBi's log slopes"
                                  if constant else
                                  "(t - i) log alpha_ti, log alpha_ti = -exp(A_log) softplus(x_t w_query + x_i w_key "
                                  "+ dt_bias) per layer/head, w_key initialized zero and the other gate parameters "
                                  "with Gated DeltaNet's initialization; x_t and x_i are the query and key tokens' "
                                  "activations after the block input RMSNorm"
                                  if endpoint else
                                  ("(t - i) log alpha_t, log alpha_t = " if gate_mode == "query_distance"
                                   else "sum_(j=i+1..t) log alpha_j, log alpha_t = ")
                                  + (SIGMOID_GATE_TEXT if sigmoid_gate else
                                     "-exp(A_log) softplus(x_t w_alpha + dt_bias) per layer/head, with Gated "
                                     "DeltaNet's initialization")
                                  + "; x_t is the activation after the block input RMSNorm")),
        )
    if mode != "fixed":
        identity.update({
            "quadratic_mode": mode,
            "quadratic_sharing": config.model.quadratic_sharing,
            "quadratic_parameter_count": (2 if config.model.quadratic_sharing == "global" else
                                          2 * config.model.num_layers * config.model.num_heads),
        })
    if config.model.qk_norm:
        identity.update(qk_norm_identity(config.model))
    scaling = config.model.attention_output_scaling
    if scaling != "none":
        identity.update(
            attention_output_scaling=scaling, attention_output_normalization=scaling,
            attention_formula=identity.get("attention_formula", "causal_softmax(QK^T / sqrt(d_k)) V") + (
                ", divided by the number of visible keys t" if scaling == "inverse_position"
                else ", then per-head RMSNorm over value channels with a learned gain"))
    if config.model.attention_backend == "fused" and getattr(config.model, "attention_b1", "none") in BEA_MODES:
        from scaffolds.transformer.attention.b1 import BEA_PRECISION

        identity.update(attention_implementation="triton_bea", attention_b1_dot_precision=BEA_PRECISION,
                        query_block_size=64, key_block_size=64,
                        diagnostic_backend="blocked", diagnostic_query_block_size=QUERY_BLOCK_SIZE)
    elif config.model.attention_backend == "fused" and getattr(config.model, "attention_b1", "none") == "full":
        from scaffolds.transformer.attention.b1 import FORECAST_PRECISION, FUSED_PRECISION

        precision = FORECAST_PRECISION if config.train.dtype == "float32" else FUSED_PRECISION
        identity.update(attention_implementation="triton_b1", attention_b1_dot_precision=precision,
                        query_block_size=None, diagnostic_backend="blocked", diagnostic_query_block_size=QUERY_BLOCK_SIZE)
    elif config.model.attention_backend == "fused" and config.model.positional_encoding != "path":
        if not normalized:
            from scaffolds.transformer.attention.backends.fused_unnormalized import _tile_sizes
        else:
            from scaffolds.transformer.attention.backends.fused_taylor import _tile_sizes
        block_q, block_k = ((None, None) if degree is None and normalized else
                           _tile_sizes(config.model.qk_head_dim, config.model.value_head_dim))
        if has_score_mlp(config.model):
            from scaffolds.transformer.attention.backends.fused_score_mlp import BLOCK_K, BLOCK_Q

            block_q, block_k = BLOCK_Q, BLOCK_K
        identity.update({
            "attention_implementation": ("pallas_triton_score_mlp" if has_score_mlp(config.model) else
                                         "pallas_triton_query_key_polynomial" if key_conditioned else
                                         "pallas_triton_query_polynomial" if query_tanh or query_sigmoid else
                                         "pallas_triton_linear_plus_fp32_prefix_sum" if query_conditioned else
                                         "cudnn" if degree is None and normalized else "pallas_triton"),
            "query_block_size": block_q,
            "key_block_size": block_k,
            "diagnostic_backend": "blocked",
            "diagnostic_query_block_size": QUERY_BLOCK_SIZE,
        })
    elif config.model.attention_backend == "mosaic":
        from scaffolds.transformer.attention.backends.mosaic.api import default_precision
        from scaffolds.transformer.attention.backends.mosaic.score_bias import SHIFT_OF_MODE, implementation_name

        # Tiles differ between the Hopper and Blackwell kernels; the GPU is recorded with the hardware.
        gate = config.model.attention_forget_gate
        endpoint = gate and config.model.attention_forget_gate_conditioning == "query_key"
        per_order = gate and getattr(config.model, "attention_forget_gate_per_order", False)
        cumulative = per_order and config.model.attention_forget_gate_mode == "cumulative"
        score_bias = getattr(config.model, "attention_score_bias", "none")
        transform = getattr(config.model, "attention_score_transform", "identity")
        prefactor = getattr(config.model, "attention_score_prefactor", "none")
        identity.update({
            # Score biases run their own kernels, which name themselves; a score transform and a prefactor run
            # the query polynomial's kernels with phi(s) and f(s) in their tiles.
            "attention_implementation": (implementation_name("endpoint" if endpoint and per_order else "none",
                                                             SHIFT_OF_MODE[score_bias])
                                         if score_bias != "none"
                                         else "pallas_mosaic_gpu_query_polynomial_per_order_cumulative_decay"
                                         if cumulative
                                         else "pallas_mosaic_gpu_query_polynomial_per_order_endpoint_decay"
                                         if endpoint and per_order
                                         else "pallas_mosaic_gpu_query_polynomial_per_order_query_decay" if per_order
                                         else "pallas_mosaic_gpu_query_polynomial_endpoint_decay" if endpoint
                                         else "pallas_mosaic_gpu_query_polynomial_query_decay" if gate
                                         else "pallas_mosaic_gpu_query_polynomial_per_degree_values" if key_conditioned
                                         else f"pallas_mosaic_gpu_query_polynomial_{transform}_scores"
                                         if transform != "identity"
                                         else "pallas_mosaic_gpu_query_polynomial" if query_tanh or query_sigmoid
                                         else "pallas_mosaic_gpu_query_polynomial_equal_coefficients"
                                         if not normalized else "pallas_mosaic_gpu")
            + ("" if prefactor == "none" else f"_times_{prefactor}"),
            # Unnormalized kernels share the query-coefficient family; only normalized ones divide by a row sum.
            "attention_weight_precision": default_precision("taylor" if normalized else "query", degree),
            "query_block_size": None,
            "key_block_size": None,
            "diagnostic_backend": "blocked",
            "diagnostic_query_block_size": QUERY_BLOCK_SIZE,
        })
    elif config.model.attention_backend in ("manual", "xla", "cudnn"):
        identity.update({
            "query_block_size": None,
            "diagnostic_backend": "blocked",
            "diagnostic_query_block_size": QUERY_BLOCK_SIZE,
        })
    elif (config.model.attention_backend == "blocked"
          and getattr(config.model, "attention_blocked_implementation", "scan") == "strips"):
        # Causal query strips with FP32 dK/dV sums train; diagnostics come from the historical scan.
        identity.update({
            "attention_implementation": "blocked_causal_strips",
            "attention_blocked_implementation": "strips",
            "attention_strip_size": STRIP_SIZE,
            "query_block_size": None,
            "diagnostic_backend": "blocked",
            "diagnostic_query_block_size": QUERY_BLOCK_SIZE,
        })
    if config.model.positional_encoding == "path":
        from scaffolds.transformer.attention.backends.fla_path_attention import SPLIT
        from scaffolds.transformer.attention.path import CHUNK_SIZE

        model = config.model
        identity.update({
            "positional_encoding": "path",
            "path_w_rank": model.path_w_rank,
            "path_conv_size": model.path_conv_size,
            "path_parameter_count": model.num_layers * (model.hidden_size * model.path_w_rank + model.num_heads * (
                (model.path_w_rank + model.path_conv_size) * model.qk_head_dim + model.hidden_size + 1)),
            "attention_implementation": "jax_path_chunked_ut_transform",
            "path_chunk_size": CHUNK_SIZE,
            "query_block_size": None,
            "diagnostic_backend": "jax_path_chunked_ut_transform",
            **({"attention_implementation": {"softmax": "fla_parallel_path_attention_triton",
                                             "exp": "fla_parallel_path_attention_triton_times_row_sum",
                                             "query_polynomial": "fla_parallel_path_query_polynomial_triton",
                                             }[model.path_kernel()],
                # FLA sizes its tiles from the GPU's shared memory: 64-token UT-transform chunks and
                # key blocks, 128-token query blocks, and 512-token splits on H100 and B300.
                "path_chunk_size": None, "path_split_size": SPLIT, "key_block_size": None,
                "attention_kernel_dot_precision": "tf32"}
               if model.attention_backend == "fused" else {}),
            "attention_score_position_encoding": (
                "PaTH: s_ts = q_t^T H_t ... H_(s+1) k_s / sqrt(d_k), H_t = I - beta_t w_t w_t^T; "
                "w_t = L2norm(SiLU(causal_conv(x_t W_down W_up))) per head, beta_t = 2 sigmoid(x_t W_beta + b); no RoPE"),
        })
        if "attention_formula" in identity:
            identity["attention_formula"] = identity["attention_formula"].replace(
                "s_ti = Q_t K_i^T / sqrt(d_k)", "s_ti = q_t^T H_t ... H_(i+1) k_i / sqrt(d_k)")
        if model.attention_forget_gate:
            identity["attention_implementation"] += "_forget_gate"
    if (forget_gate and query_conditioned and not input_free_gate and not gate_per_order
            and (gate_conditioning != "query" or gate_rate_activation != "softplus")):
        # Query polynomials' shared endpoint variants; softmax, the exponential, the input-free gate and
        # per-order gates state theirs above.
        prefix = identity["attention_formula"].split("; each weight is multiplied")[0]
        if gate_conditioning == "query_key":
            gate_formula = ("exp(-(t-i) exp(A_log) softplus(x_t w_query + x_i w_key + dt_bias)) per layer/head; "
                            "w_key initialized zero, other gate parameters use Gated DeltaNet initialization")
        else:
            gate_formula = ("exp(-(t-i) exp(A_log) sigmoid(x_t w_query + dt_bias)) per layer/head; "
                            "sigmoid(dt_bias) matches the legacy softplus bias draw at zero input")
        identity["attention_formula"] = prefix + "; each weight is multiplied by " + gate_formula
    release = coefficient_release(config)
    if release is not None:
        identity.update(_release_identity(config, release, identity["attention_formula"]))
    if getattr(config.model, "attention_score_bias", "none") != "none":
        # A final pass over the complete formula: every other clause is already in place.
        identity.update(_score_bias_identity(config.model, identity["attention_formula"]))
    static_sos = (has_sum_of_squares_kernel(config.model) and not normalized and not query_conditioned)
    if not static_sos and (getattr(config.model, "attention_score_transform", "identity") != "identity"
                          or getattr(config.model, "attention_score_prefactor", "none") != "none"
                          or getattr(config.model, "attention_coefficient_constant_initial", None) is not None):
        identity.update(_score_transform_identity(config.model, identity["attention_formula"]))
    if query_conditioned and config.model.attention_coefficient_parameterization == "sum_of_squares":
        power = getattr(config.model, "attention_coefficient_input_power", 0)
        core_degree = degree - power
        transform = getattr(config.model, "attention_score_transform", "identity")
        polynomial = "z * h_t(z)" if power else "h_t(z)"
        pure_factors = config.model.attention_coefficient_activation == "pure_tanh"
        inner_bias = pure_factors and config.model.attention_coefficient_tanh_bias
        # Pure tanh generates each factor's fraction of its Taylor factor; the affine generator its offset from it.
        factors = ("F_j(x_t) = f_j tanh(W_j^T x_t" + (" + beta_j" if inner_bias else "") + "); fixed f factorizes T_"
                   f"{core_degree}, W initially "
                   + ("zero" if config.model.attention_coefficient_projection_initial_std == 0 else
                      f"N(0, {config.model.attention_coefficient_projection_initial_std:g}^2)")
                   + (f", beta initially {config.model.attention_coefficient_tanh_bias_initial:.9g}" if inner_bias else "")
                   if pure_factors else
                   "F_j(x_t) = f_j (1 + g_j(x_t))/2, g_j = b_j + a_j tanh(W_j^T x_t); fixed f factorizes T_"
                   f"{core_degree}, b initially "
                   + ("2 F_j / f_j - 1 for the factors A = z, B = 0.01, so h_t starts at z^2 + 10^-4"
                      if config.model.attention_coefficient_initialization == "square" else "1")
                   + f", a initially {config.model.attention_coefficient_amplitude_initial:g}")
        formula = (f"sum_(i<=t) p_t(z_ti) v_i; p_t(z) = {polynomial}; "
                   f"h_t(z) = A_t(z)^2 + B_t(z)^2, deg A = {core_degree // 2}, "
                   f"deg B = {core_degree // 2 - 1}; square factors {factors}; "
                   f"z = {'softplus(s)' if transform == 'softplus' else 'exp(s)' if transform == 'exp' else 's'}, "
                   "s = Q_t K_i^T / sqrt(d_k); "
                   "x_t is the pre-attention RMSNorm activation; factors and expanded coefficients computed in FP32")
        if getattr(config.model, "attention_coefficient_zero_constant", False):
            formula = (f"sum_(i<=t) h_t(z_ti) v_i; h_t(z) = U_t(z)^2 + V_t(z)^2; "
                       f"deg U = {core_degree // 2}, deg V = {core_degree // 2 - 1}; "
                       "U_0 = V_0 = 0 structurally; each nonconstant factor coefficient "
                       "F_j(x_t) = f_j (1 + b_j + a_j tanh(W_j^T x_t))/2; "
                       f"fixed nonconstant f_j are retained from the Taylor square factors of T_{core_degree}, "
                       f"b initially 1, a initially {config.model.attention_coefficient_amplitude_initial:g}; "
                       "z = softplus(s), s = Q_t K_i^T / sqrt(d_k); x_t is the pre-attention RMSNorm activation; "
                       "factors and expanded coefficients computed in FP32")
        if scaling != "none":
            formula += ("; then per-head RMSNorm over value channels with a learned gain"
                        if scaling == "head_rms_norm" else "; divided by the number of visible keys")
        identity.update(
            attention_formula=formula,
            attention_output_normalization=False if scaling == "none" else scaling,
            attention_coefficient_input_power=power,
            attention_coefficient_core_degree=core_degree,
            attention_coefficient_factor_count=core_degree + 1,
            attention_coefficient_effective_count=degree + 1,
            # W with b and a, or pure tanh's W with its inner bias if any.
            attention_coefficient_count=(core_degree + 1) * (
                config.model.hidden_size + (int(inner_bias) if pure_factors else 2))
            * config.model.num_layers * config.model.num_heads,
            attention_coefficient_numerical_note=("The expanded polynomial is algebraically nonnegative on its "
                                                "input domain but can round negative near roots."),
        )
    if static_sos:
        power = getattr(config.model, "attention_coefficient_input_power", 0)
        core_degree = degree - power
        transform = getattr(config.model, "attention_score_transform", "identity")
        stored_form = getattr(config.model, "attention_static_sos_parameterization", "direct")
        factor_map = (f"F_j = f_j (1+b_j)/2, b initially 1, fixed f factorizes T_{core_degree}"
                      if stored_form == "relative_taylor" else
                      f"F_j learned directly, initially the square factors of T_{core_degree}")
        formula = (f"sum_(i<=t) p(z_ti) v_i; p(z) = {'z h(z)' if power else 'h(z)'}; "
                   f"h(z) = A(z)^2 + B(z)^2, deg A = {core_degree // 2}, deg B = {core_degree // 2 - 1}; "
                   f"static factors {factor_map}, sharing {sharing}; "
                   f"z = {'softplus(s)' if transform == 'softplus' else 'exp(s)' if transform == 'exp' else 's'}, "
                   "s = Q_t K_i^T / sqrt(d_k); "
                   "factors and expanded coefficients computed in FP32")
        if scaling != "none":
            formula += ("; then per-head RMSNorm over value channels with a learned gain"
                        if scaling == "head_rms_norm" else "; divided by the number of visible keys")
        multiplier = {"global": 1, "per_layer": config.model.num_layers,
                      "per_head": config.model.num_layers * config.model.num_heads}[sharing]
        identity.update(
            attention_kernel="static_polynomial_sum_of_squares_unnormalized",
            attention_formula=formula,
            attention_score_transform=transform,
            attention_static_sos_parameterization=stored_form,
            attention_coefficient_input_power=power,
            attention_coefficient_core_degree=core_degree,
            attention_coefficient_factor_count=core_degree + 1,
            attention_coefficient_effective_count=degree + 1,
            attention_coefficient_count=(core_degree + 1) * multiplier,
            attention_coefficient_numerical_note=("The expanded polynomial is algebraically nonnegative on its "
                                                "input domain but can round negative near roots."),
        )
    if getattr(config.model, "attention_coefficient_input_normalization", "none") == "l2":
        from scaffolds.transformer.attention.input_dependent import COEFFICIENT_INPUT_L2_EPS
        source = getattr(config.model, "attention_coefficient_input_source", "post_rmsnorm")
        if source == "pre_rmsnorm":
            input_name = "unit_l2_of_pre_attention_residual_activation"
            formula_suffix = (
                "; only the coefficient generator replaces x_t by h_t / max(||h_t||_2, 1e-6), "
                "where h_t is the raw attention input before shared pre-attention RMSNorm; "
                "no RMSNorm channel gain enters this coefficient input; Q/K/V retain RMSNorm(h_t); "
                "W remains trainable and unnormalized")
        else:
            input_name = "unit_l2_of_pre_attention_rmsnorm_activation"
            formula_suffix = (
                "; only the coefficient generator replaces x_t by x_t / max(||x_t||_2, 1e-6), "
                "after the learned RMSNorm channel gain; Q/K/V receive the original x_t; "
                "W remains trainable and unnormalized")
        identity.update(
            attention_coefficient_input=input_name,
            attention_coefficient_input_source=source,
            attention_coefficient_input_normalization="l2",
            attention_coefficient_input_l2_epsilon=COEFFICIENT_INPUT_L2_EPS,
            attention_formula=identity["attention_formula"] + formula_suffix)
    if getattr(config.model, "attention_coefficient_zero_constant", False):
        from scaffolds.transformer.attention.parameters import coefficient_coordinates

        coordinates = coefficient_coordinates(config.model)
        square = config.model.attention_coefficient_parameterization == "sum_of_squares"
        labels = ([f"U{r}" for r in range(degree // 2 + 1)]
                  + [f"V{r}" for r in range(degree // 2)]) if square else [f"r{r}" for r in range(degree + 1)]
        identity.update(
            attention_coefficient_zero_constant=True,
            attention_coefficient_active_coordinates=[labels[index] for index in coordinates],
            attention_coefficient_structural_zero_orders=[0, 1] if square else [0],
            attention_coefficient_count=len(coordinates) * (config.model.hidden_size + 2 if query_conditioned else 1)
            * config.model.num_layers * config.model.num_heads,
            attention_formula=identity["attention_formula"] + (
                "; only U_1..U_k and V_1..V_(k-1) have generators; expanded c_0 = c_1 = 0"
                if square else "; c_0 = 0 structurally; only orders 1..m have learned parameters"))
        if square:
            identity["attention_coefficient_factor_count"] = len(coordinates)
    from scaffolds.transformer.configs.base import _exponential_kernel

    if getattr(config.model, "attention_score_prefactor", "none") != "none" and not _exponential_kernel(config.model):
        # A final pass over the complete polynomial formula (the exponential records its own above).
        identity.update(_polynomial_prefactor_identity(config.model, identity["attention_formula"]))
    if getattr(config.model, "attention_exp_shift", "none") != "none":
        # How the complete formula is evaluated (attention/output_scaling.py); the fused kernels are their own.
        identity.update(
            attention_exp_shift=config.model.attention_exp_shift,
            attention_formula=identity["attention_formula"] + (
                "; each row evaluated with its exponents shifted by their causal maximum m_t, a constant to "
                "differentiation, and the RMSNorm epsilon scaled by e^(-2 m_t): the same function, finite where the "
                "unshifted exponential overflows FP32"))
        if identity["attention_implementation"] == "pallas_triton":
            identity["attention_implementation"] = "pallas_triton_row_max_shifted"
    if getattr(config.model, "attention_polynomial_shift", "none") != "none":
        # Each causal key bounds the prefactor at s times the polynomial powers of z.
        prefactor = getattr(config.model, "attention_score_prefactor", "none")
        shift = ("M log max(1, max_i |z_ti|) over its transformed scores" if prefactor == "none" else
                 "max(0, max_i [log f(s_ti) + M log max(1, |z_ti|)]) over its causal keys")
        identity.update(
            attention_polynomial_shift=config.model.attention_polynomial_shift,
            attention_implementation=("triton_row_power_shifted_polynomial"
                                      if config.model.attention_backend == "fused"
                                      else "blocked_row_power_shifted_polynomial") + (
                "" if prefactor == "none" else f"_times_{prefactor}"),
            attention_formula=identity["attention_formula"] + (
                f"; each row evaluated in units e^(-m_t), m_t = {shift}, a constant to differentiation, "
                "with the RMSNorm epsilon scaled by e^(-2 m_t): the same "
                "function, finite where z^M overflows FP32"))
    if config.model.attention_coefficient_exp_gate:
        identity.update(
            attention_kernel="query_gated_even_polynomial_plus_exp",
            diagnostic_backend="blocked",
            diagnostic_query_block_size=min(32, config.model.max_seq_len),
            attention_coefficient_exp_gate=True,
            attention_formula=identity["attention_formula"] + (
                "; g_exp = sigmoid(x_t W_exp + b_exp) uses the same unit-L2 input and a separate "
                "projection with b_exp initially zero; both branches share a causal row shift "
                "carried into the output RMSNorm epsilon"))
        if config.model.attention_backend == "fused":
            identity["attention_implementation"] = "triton_even_gate_exp_row_shift"
        else:
            identity.update(attention_implementation="blocked_even_gate_exp_row_shift",
                            query_block_size=min(32, config.model.max_seq_len))
    negative_branch = getattr(config.model, "attention_negative_score_branch", "none")
    if negative_branch != "none":
        negative_formula = {
            "exp_times_sos": "exp(s) h_t(s)",
            "exp_times_origin": "exp(s) h_t(0)",
            "positive_quartic": "h_t(0)/D_t(-s) with positive quartic coefficients and fixed D_t(0)=1",
            "sos_quartic": "h_t(0)/D_t(-s) with a floored quartic sum of squares and fixed D_t(0)=1",
            "signed_quartic": "h_t(0)/D_t(-s) with signed quartic coefficients and fixed D_t(0)=1",
        }[negative_branch]
        identity.update(attention_negative_score_branch=negative_branch,
                        attention_formula=identity["attention_formula"] +
                        f"; use this query polynomial h_t(s) for s>=0 and {negative_formula} for s<0")
    if getattr(config.model, "attention_head_rms_prescale", "none") != "none":
        # How the formula's head RMSNorm is evaluated (attention/output_scaling.py), after every other clause.
        identity.update(
            attention_head_rms_prescale=config.model.attention_head_rms_prescale,
            attention_formula=identity["attention_formula"] + (
                "; head RMSNorm evaluated on each token and head's output divided by its largest magnitude, a "
                "constant to differentiation, with its epsilon divided by that magnitude's square (an output too "
                "small for that keeps its plain evaluation): the same function, with an FP32 gradient that is "
                "exact to rounding wherever FP32 holds the gradient itself (its elements are of size cotangent / "
                "output RMS, and FP32's normal range ends at 1.2e-38)"))
    if getattr(config.model, "attention_b1", "none") != "none":
        identity.update(_b1_identity(config.model))
    return identity


def _b1_identity(model) -> dict:
    """Signed mixtures of normalized bands and their positive gated-softmax control."""
    from scaffolds.transformer.attention.b1 import EPSILON

    variant = model.attention_b1
    gated = variant == "gated_softmax"
    bea = variant in BEA_MODES
    geometric = bea and variant.endswith("_geom")
    norm = "geometric_l1_l2" if geometric else "l2" if variant.endswith("_l2") else "l1"
    bands = 2 if variant == "full" or bea else 1
    learned = model.attention_b1_learn_cutoff
    if bea:
        basis = "relu(1 + delta)" if variant.startswith("tpa_") else "exp(delta)"
        denominator = ("||z||_1^(1-alpha) ||z||_2^alpha, alpha = sigmoid(4 theta) per layer, head and band, "
                       "initially 0.5" if geometric else f"||z||_{norm[-1]}")
        formula = (f"(a_8 L(u^8) + a_1 L(u)) V, u = {basis}, delta = s - causal_max(s), "
                   f"L(z) = z / Z(z), Z(z) = {denominator}, (a_8, a_1) initially (1, 0)")
    elif gated:
        formula = "softplus(a_1) causal_softmax(s) V, gate initially 1"
    else:
        terms = "a_1 L(u^8) + a_2 L(u)" if bands == 2 else "a_1 L(u^8)"
        cutoff = f"softplus(b_R) + {EPSILON:g}, initially " if learned else "fixed at "
        formula = (
            f"({terms}) V, u = relu(1 + (s - causal_max(s))/R), L(z) = z/sqrt(sum_causal(z^2) + {EPSILON:g}), "
            f"R = {cutoff}{model.attention_b1_cutoff:g}, only a_1 initially nonzero at 1")
    return {
        "attention_b1": variant,
        "attention_b1_cutoff": model.attention_b1_cutoff,
        "attention_b1_learn_cutoff": learned,
        "attention_degree": None if gated else 8,
        "attention_kernel": variant if gated or bea else f"b1_{variant}",
        **({"attention_family": "bea", "attention_coefficient_orders": [8, 1],
            "attention_coefficient_readout": "affine",
            "attention_b1_normalization": norm} if bea else {}),
        "attention_formula": formula + ". s = Q K^T / sqrt(d_k), a_m = b_m + x W_m / sqrt(d), "
                             "x the pre-attention RMSNorm activation, W initially zero",
        "attention_output_normalization": "positive_row_sum" if gated else False,
        "attention_coefficient_conditioning": "query",
        "attention_coefficient_activation": "softplus" if gated else "identity",
        "attention_coefficient_kernel_weight_decay": True,
        "attention_coefficient_sharing": "per_head",
        "attention_coefficient_count": model.num_layers * model.num_heads * (
            (model.hidden_size + 1 + int(geometric)) * bands + int(learned)),
        "attention_weight_precision": "float32",
    }


# Named by their arrays: the coefficient generator's formula already uses b, a and W, and v_i is a value vector.
SCORE_BIAS_FORMULAS = {
    "static": "beta_r(t,i) = score_bias_offset_r per layer/head/order, initially 0",
    "query": ("beta_r(t,i) = score_bias_offset_r + score_bias_amplitude_r tanh(x_t score_bias_query_kernel_r) per "
              "layer/head/order, score_bias_offset initially 0, score_bias_amplitude initially 1, "
              "score_bias_query_kernel initially zero; x_t is the query token's activation after the block input "
              "RMSNorm"),
    "query_key": ("beta_r(t,i) = score_bias_offset_r + score_bias_amplitude_r tanh(x_t score_bias_query_kernel_r + "
                  "x_i score_bias_key_kernel_r) per layer/head/order, score_bias_offset initially 0, "
                  "score_bias_amplitude initially 1, score_bias_query_kernel and score_bias_key_kernel initially "
                  "zero; x_t and x_i are the query and key tokens' activations after the block input RMSNorm"),
}
OUTPUT_SCALING_SUFFIXES = (", divided by the number of visible keys t",
                           ", then per-head RMSNorm over value channels with a learned gain")
# The output-scaling clauses of the SoS formulas, which end their own formula with a semicolon.
SOS_OUTPUT_SCALING_SUFFIXES = ("; then per-head RMSNorm over value channels with a learned gain",
                               "; divided by the number of visible keys")


def _polynomial_prefactor_identity(model, formula: str) -> dict:
    """A polynomial's prefactor (attention/pieces.py): every weight is multiplied by f(s_ti) of the raw score,
    recorded with f's definition before any trailing output-scaling clause; a signed prefactor (swish) makes
    the weights signed."""
    from scaffolds.transformer.attention.score_transform import PREFACTOR_FORMULAS, SIGNED_FUNCTIONS

    prefactor = model.attention_score_prefactor
    # Before the output-scaling clause wherever it stands (a static formula's transform definition follows it).
    at = min((formula.index(suffix) for suffix in (*OUTPUT_SCALING_SUFFIXES, *SOS_OUTPUT_SCALING_SUFFIXES)
              if suffix in formula), default=len(formula))
    clause = (f"; every weight is multiplied by the prefactor f(s_ti) of the raw score s_ti = Q_t K_i^T / sqrt(d_k), "
              f"{PREFACTOR_FORMULAS[prefactor]}")
    identity = {"attention_score_transform": model.attention_score_transform, "attention_score_prefactor": prefactor,
                "attention_formula": formula[:at] + clause + formula[at:]}
    if prefactor in SIGNED_FUNCTIONS:
        identity["attention_signed"] = True
    return identity


def _score_bias_identity(model, formula: str) -> dict:
    """Per-degree score biases: their mode, parameters and weight decay, and the formula with order
    r >= 1 reading (s_ti + beta_r(t,i))^r, the definition placed before any output-scaling clause."""
    from scaffolds.transformer.attention.score_bias import parameter_specs

    mode, degree = model.attention_score_bias, model.attention_degree
    if "s_ti^r" not in formula:
        raise ValueError("Score biases shift the s_ti^r of a query polynomial formula, which this one lacks")
    specs = parameter_specs(hidden_size=model.hidden_size, degree=degree, mode=mode)
    suffix = next((suffix for suffix in OUTPUT_SCALING_SUFFIXES if formula.endswith(suffix)), "")
    body = formula[:len(formula) - len(suffix)].replace("s_ti^r", "(s_ti + beta_r(t,i))^r")
    definition = (f"; order r = 1..{degree} reads its own biased score and order 0 is unshifted (beta_0 = 0): "
                  f"{SCORE_BIAS_FORMULAS[mode]}; the shifted powers are evaluated directly, never expanded into "
                  "unshifted powers, and a positive biased score does not imply a positive weight, since the "
                  "coefficients are signed")
    return {
        "attention_score_bias": mode,
        "score_bias_parameter_count": sum(len(spec.initial) for spec in specs) * model.num_layers * model.num_heads,
        "score_bias_weight_decay": {spec.name: spec.weight_decay for spec in specs},
        "attention_formula": body + definition + suffix,
    }


def _exponential_score_function_identity(model, formula: str) -> dict:
    """The exponential's score functions (attention/pieces.py): each weight exp(s_ti), its decay inside the
    exponent, becomes f(s_ti) exp(phi(s_ti) + log D_ti), recorded after every other clause."""
    from scaffolds.transformer.attention.pieces import ScoreFunction, exponential_kernel_name
    from scaffolds.transformer.attention.score_transform import FORMULAS, PREFACTOR_FORMULAS

    score_function = ScoreFunction(model.attention_score_transform, model.attention_score_prefactor)
    phi = "s_ti" if score_function.transform == "identity" else f"{score_function.transform}(s_ti)"
    factor = "" if score_function.prefactor == "none" else f"{score_function.prefactor}(s_ti) "
    definitions = ([FORMULAS[score_function.transform]] if score_function.transform != "identity" else []) + (
        [PREFACTOR_FORMULAS[score_function.prefactor]] if score_function.prefactor != "none" else [])
    clause = (f"; score functions: every weight exp(s_ti) is {factor}exp({phi}) (a forget gate's log decay "
              f"stays in the exponent), s_ti = Q_t K_i^T / sqrt(d_k); " + "; ".join(definitions))
    return {"attention_score_transform": score_function.transform,
            "attention_score_prefactor": score_function.prefactor,
            "attention_kernel": exponential_kernel_name(score_function, normalized=model.attention_normalization),
            "attention_formula": formula + clause}


def _score_transform_identity(model, formula: str) -> dict:
    """A score transform (the polynomial reads z_ti = phi(s_ti)) and a constant-coefficient start (b_0's start
    in place of Taylor's 1), each recorded only for recipes that set it, in the query polynomial's formula. A
    polynomial's prefactor is recorded by a final pass (``_polynomial_prefactor_identity``)."""
    from scaffolds.transformer.attention.score_transform import FORMULAS, SIGNED_FUNCTIONS

    transform = getattr(model, "attention_score_transform", "identity")
    start = getattr(model, "attention_coefficient_constant_initial", None)
    from scaffolds.transformer.configs.base import _exponential_kernel

    if _exponential_kernel(model):
        return _exponential_score_function_identity(model, formula)
    identity = {}
    if transform != "identity":
        if (model.attention_coefficient_conditioning == "static"
                and model.attention_fixed_coefficients == (0.0, 1.0) and model.attention_degree == 1):
            # Preserve the following QK-normalization and output-scaling clauses.
            prefix = "causal_p_1(QK^T / sqrt(d_k)) V, p(x) = sum_(r<=1) c_r x^r, fixed c"
            if prefix not in formula:
                raise ValueError("Fixed pointwise attention requires its fixed linear polynomial formula")
            return {"attention_score_transform": transform, "attention_kernel": f"{transform}_unnormalized",
                    "attention_signed": transform in SIGNED_FUNCTIONS,
                    "attention_formula": formula.replace(
                        prefix, f"sum_(i<=t) {transform}(s_ti) v_i, s_ti = Q_t K_i^T / sqrt(d_k)", 1)}
        if model.attention_coefficient_conditioning == "static" and model.attention_fixed_coefficients is None:
            # Learned static direct coefficients (the zero constant optional) at z = softplus(s).
            formula = formula.replace("QK^T / sqrt(d_k)", "softplus(QK^T / sqrt(d_k))")
            formula += "; " + FORMULAS[transform]
        else:
            if "s_ti^r" not in formula or "s_ti = Q_t K_i^T / sqrt(d_k)" not in formula:
                raise ValueError("A score transform replaces the s_ti^r of a query polynomial formula, which this one lacks")
            formula = formula.replace("s_ti^r", "z_ti^r").replace(
                "s_ti = Q_t K_i^T / sqrt(d_k)", f"{FORMULAS[transform]}, s_ti = Q_t K_i^T / sqrt(d_k)", 1)
        identity["attention_score_transform"] = transform
    if start is not None:
        if "b_r initially 1/r!" not in formula:
            raise ValueError("A constant-coefficient start changes the b_r of a tanh query polynomial formula, which "
                             "this one lacks")
        formula = formula.replace("b_r initially 1/r!", f"b_r initially 1/r! for r >= 1 and b_0 initially {start:g}", 1)
        identity["attention_coefficient_constant_initial"] = start
    return {**identity, "attention_formula": formula}


def _release_identity(config, release, formula: str) -> dict:
    """The coefficient release schedule, recorded only for recipes that set one."""
    optim, degree = config.optim, config.model.attention_degree
    start, end = optim.coefficient_release_step, optim.coefficient_release_end_step
    entries = ("b_r, a_r, and column r of W" if config.model.attention_coefficient_conditioning == "query"
               else "c_r")
    counts = list(release.counts)
    when = (f"s_r = {start} for every order" if release.schedule == "all" else
            f"s_r = {start} + floor(r ({end} - {start}) / {degree}) = {counts}, lowest order first")
    return {
        "coefficient_release_schedule": release.schedule,
        "coefficient_release_step": start,
        **({"coefficient_release_end_step": end} if release.schedule == "by_order" else {}),
        "coefficient_release_counts": counts,
        "attention_formula": (
            f"{formula}; order r's stored coefficients ({entries}) stay at their initial values for "
            f"optimizer updates k < s_r (gradient zeroed before clipping, update zeroed after AdamW) "
            f"and train for k >= s_r, the update logged as step k + 1, {when}"),
    }


def spline_identity(model) -> dict:
    """The B-spline score function's basis, start, parameters, and formula (attention/spline.py)."""
    from scaffolds.transformer.attention.spline import (
        basis_count, clamped_knot_vector, piece_centres, initial_coefficients,
    )

    degree, knots = model.attention_degree, tuple(model.attention_spline_knots)
    count = basis_count(knots, degree)
    query = model.attention_coefficient_conditioning == "query"
    shown = "[" + ", ".join(f"{knot:g}" for knot in knots) + "]"
    basis = (f"f(s) = sum_(j<{count}) theta_j B_j(s), B_j the degree-{degree} B-splines on the knots {shown} "
             f"with each endpoint repeated {degree + 1} times (C^{degree - 1} at the interior knots); outside "
             f"[{knots[0]:g}, {knots[-1]:g}] f continues its first or last polynomial piece")
    start = f"the exact B-spline coefficients of T_{degree}(s) = sum_(r<={degree}) s^r / r!, so f = T_{degree}"
    initialization = model.attention_coefficient_initialization
    intercept, slope = model.attention_spline_initial_intercept, model.attention_spline_initial_slope
    powers = model.attention_spline_initial_power_coefficients
    if initialization == "affine":
        start = f"the exact B-spline coefficients of the affine function f(s) = {intercept:g} + ({slope:g})*s"
    if initialization == "polynomial":
        terms = " + ".join(f"({coefficient:g})*s^{r}" for r, coefficient in enumerate(powers))
        start = f"the exact B-spline coefficients of the polynomial f(s) = {terms}"
    if query:
        spread = model.attention_coefficient_projection_initial_std
        amplitude = model.attention_coefficient_amplitude_initial
        generator = (f"theta_j(x_t) = b_j + a_j*tanh(x_t W_j) per layer/head, "
                     + (f"W initially N(0, {spread:g}^2) per entry" if spread else "W initially zero")
                     + f", a initially {amplitude:g}, b initially {start}; "
                     "x_t is the activation after the block input RMSNorm")
        formula = f"sum_(i<=t) f_t(s_ti) v_i, s_ti = Q_t K_i^T / sqrt(d_k); {basis}; {generator}"
        per_layer_head = count * (model.hidden_size + 2)
    else:
        formula = (f"sum_(i<=t) f(s_ti) v_i, s_ti = Q_t K_i^T / sqrt(d_k); {basis}; "
                   f"theta learned per layer/head, initially {start}")
        per_layer_head = count
    identity = {
        "attention_kernel": "query_spline_unnormalized" if query else "learned_spline_unnormalized",
        "attention_kernel_basis": "bspline",
        "attention_formula": formula,
        "attention_score_scale": "1/sqrt(d_k)",
        "attention_output_normalization": False,
        "attention_signed": True,
        "attention_spline_knots": list(knots),
        "attention_spline_knot_vector": [float(knot) for knot in clamped_knot_vector(knots, degree)],
        "attention_spline_basis_count": count,
        "attention_spline_extrapolation": "first_and_last_pieces_continued",
        "attention_spline_evaluation": ("per-piece local polynomials sum_r P_jr (s - c_j)^r from a fixed exact "
                                        "linear map of theta, Horner's rule in the compute dtype (FP32)"),
        "attention_spline_piece_centres": [float(centre) for centre in piece_centres(knots)],
        "attention_spline_initial_coefficients": [str(value) for value in initial_coefficients(
            knots, degree, initialization, intercept=intercept, slope=slope, power_coefficients=powers)],
        "attention_coefficients": "learned",
        "attention_coefficient_parameterization": "direct",
        "attention_coefficient_initialization": initialization,
        "attention_coefficient_sharing": "per_head",
        "attention_coefficient_count": per_layer_head * model.num_layers * model.num_heads,
        "attention_coefficient_conditioning": model.attention_coefficient_conditioning,
        "coefficient_penalty": 0.0,
    }
    if initialization == "polynomial":
        identity["attention_spline_initial_power_coefficients"] = list(powers)
    if initialization == "affine":
        identity.update(attention_spline_initial_intercept=intercept, attention_spline_initial_slope=slope)
    if query:
        identity.update(
            attention_coefficient_activation="tanh",
            attention_coefficient_input="pre_attention_rmsnorm_activation",
            attention_coefficient_projection_dtype="float32",
            attention_coefficient_amplitude_initial=model.attention_coefficient_amplitude_initial,
            attention_coefficient_projection_initial_std=model.attention_coefficient_projection_initial_std,
            **({"attention_coefficient_kernel_weight_decay": True}
               if model.attention_coefficient_kernel_weight_decay else {}),
        )
    return identity


def score_mlp_identity(model) -> dict:
    """The score MLP's formula, frozen settings, and parameter count, beside the mechanism identity."""
    from scaffolds.transformer.attention.score_mlp import KERNEL_NAMES

    width, form = model.attention_score_mlp_width, model.attention_score_mlp_form
    architecture = getattr(model, "attention_score_mlp_architecture", "dynamic_readout")
    conventional = architecture == "conventional"
    if conventional:
        kernel = f"b_out + sum_(j=1..{width}) a_j SiLU(w_j s_ti + x_t U_j + b_j) / sqrt({width})"
        definition = ("a_j, w_j, U_j, b_j, b_out learned per layer/head; "
                      "a_j and w_j initially independent N(0,1), U_j initially independent N(0,1/hidden_size), "
                      "b_j and b_out initially zero")
        parameters_per_head = width * (model.hidden_size + 3) + 1
        initialization = {
            "attention_score_mlp_initialization": "grouped_fan_in",
            "attention_score_mlp_readout_scale": 1 / math.sqrt(width),
            "attention_score_mlp_readout_initial_std": 1.0,
            "attention_score_mlp_slope_initial_std": 1.0,
            "attention_score_mlp_projection_initial_std": 1 / math.sqrt(model.hidden_size),
            "attention_score_mlp_offset_initial": [0.0] * width,
            "attention_score_mlp_output_bias_initial": 0.0,
        }
    else:
        units = f"sum_(j=1..{width}) a_j(x_t) SiLU(w_j s_ti + b_j(x_t))"
        kernel = units if form == "kernel" else f"exp(s_ti) (1 + {units})"
        definition = ("a_j(x_t) = alpha_j + x_t A_j and b_j(x_t) = beta_j + x_t B_j per layer/head; "
                      "A, B initially zero, alpha, w, beta initially the recipe constants")
        parameters_per_head = width * (2 * model.hidden_size + 3)
        initialization = {f"attention_score_mlp_{name}_initial":
                          list(getattr(model, f"attention_score_mlp_{name}_initial"))
                          for name in ("amplitude", "slope", "offset")}
    gate = getattr(model, "attention_forget_gate", False)
    formula = (f"sum_(i<=t) f(x_t, s_ti) v_i, f(x_t, s_ti) = {kernel}, "
               "s_ti = Q_t K_i^T / sqrt(d_k), never divided by a row sum; "
               f"{definition}; x_t the activation after the block input RMSNorm")
    if gate:
        formula += ("; each weight is multiplied by exp(L_t - L_i), L_t = sum_(r<=t) log g_r, log g_t = "
                    "-exp(A_log) softplus(x_t w_g + dt_bias) per layer/head, with Gated DeltaNet's initialization")
    identity = {
        "attention_kernel": KERNEL_NAMES[form],
        "attention_formula": formula,
        "attention_score_scale": "1/sqrt(d_k)",
        "attention_output_normalization": False,
        "attention_score_mlp_width": width,
        "attention_score_mlp_form": form,
        "attention_score_mlp_architecture": architecture,
        "attention_score_mlp_activation": model.attention_score_mlp_activation,
        **initialization,
        "attention_score_mlp_kernel_weight_decay": conventional or model.attention_score_mlp_kernel_weight_decay,
        "attention_score_mlp_input": "pre_attention_rmsnorm_activation",
        "attention_score_mlp_dtype": "float32",
        "attention_score_mlp_parameter_count": model.num_layers * model.num_heads * parameters_per_head,
        "attention_score_mlp_backward": ("pallas_triton_query_and_key_tiles" if model.attention_backend == "fused"
                                         else "custom_vjp_over_key_chunks"),
    }
    if gate:
        identity.update(attention_forget_gate=True, attention_forget_gate_mode="cumulative",
                        forget_gate_parameter_count=(model.hidden_size + 2) * model.num_layers * model.num_heads)
    return identity


def qk_norm_identity(model) -> dict:
    """Normalization and parameter ownership recorded beside the mechanism identity."""
    from scaffolds.transformer.attention.qk_norm import initial_scale

    if model.qk_norm_type in ("rms_norm", "rms_norm_cosine"):
        identity = {
            "qk_norm": True,
            "qk_norm_type": model.qk_norm_type,
            "qk_norm_sharing": "per_layer",
            "qk_norm_eps": model.qk_norm_eps,
            "qk_norm_parameter_count": 2 * model.num_layers * model.qk_head_dim,
            "qk_norm_gain_shape": [model.num_layers, model.qk_head_dim],
            "qk_norm_initial_gain": 1.0,
            "qk_norm_gain_shared_across_heads": True,
            "qk_norm_stats_dtype": "float32",
            "attention_score_formula": (
                ("<g_Q * q / sqrt(mean(q^2) + eps), g_K * k / sqrt(mean(k^2) + eps)> / sqrt(d_K); "
                 if model.positional_encoding == "none" else
                 "<RoPE(g_Q * q / sqrt(mean(q^2) + eps)), RoPE(g_K * k / sqrt(mean(k^2) + eps))> / sqrt(d_K); ")
                + "independent Q/K channel gains per layer, shared across heads"),
            **({"positional_encoding": "none"} if model.positional_encoding == "none" else {}),
        }
        if model.qk_norm_type == "rms_norm_cosine":
            operands = ("RoPE(Q), RoPE(K)" if model.positional_encoding == "rope" else "Q, K")
            identity.update(
                qk_norm_head_scale=False,
                attention_score_scale="unit_cosine",
                attention_score_formula=(
                    f"cos({operands}), where Q and K carry per-layer RMSNorm channel gains; "
                    "each final direction is divided by max(||v||_2, eps), with no learned temperature"
                ),
            )
        if model.qk_norm_head_scale:
            head_init = float(getattr(model, "qk_norm_head_scale_initial", 1.0))
            init_clause = (
                "; gamma_h learned independently per layer/head, initially zero"
                if head_init == 1.0
                else f"; gamma_h learned independently per layer/head, initially log({head_init:g})"
            )
            identity.update(
                qk_norm_head_scale=True,
                qk_norm_head_scale_sharing="per_head",
                qk_norm_head_scale_shape=[model.num_layers, model.num_heads, 1],
                qk_norm_head_scale_initial=head_init,
                qk_norm_parameter_count=identity["qk_norm_parameter_count"] + model.num_layers * model.num_heads,
                attention_score_formula="exp(gamma_h) * " + identity["attention_score_formula"] + init_clause,
            )
            if getattr(model, "qk_norm_token_scale", "none") == "cosine":
                gate_count = model.num_layers * model.num_heads * (model.hidden_size + 1)
                identity.update(
                    qk_norm_token_scale="cosine",
                    qk_norm_token_scale_input="pre_attention_rmsnorm_activation",
                    qk_norm_token_scale_shape=[model.num_layers, model.num_heads, model.hidden_size + 1],
                    qk_norm_token_scale_initial_amplitude=0.0,
                    qk_norm_token_scale_kernel_weight_decay=getattr(
                        model, "qk_norm_token_scale_kernel_weight_decay", False),
                    qk_norm_token_scale_amplitude_weight_decay=False,
                    qk_norm_parameter_count=identity["qk_norm_parameter_count"] + gate_count,
                    attention_score_formula="exp(a_h cos(w_h, x_t)) * " + identity["attention_score_formula"]
                                            + "; a_h learned per layer/head, initially zero; w_h drawn "
                                            "N(0, 1/hidden_size), direction only; x_t is the attention input "
                                            "after the block input RMSNorm",
                )
        return identity
    return {
        "qk_norm": True,
        "qk_norm_type": "cosine_log_scale",
        "qk_norm_sharing": model.qk_norm_sharing,
        "qk_norm_initial_scale": initial_scale(model),
        "qk_norm_eps": model.qk_norm_eps,
        "qk_norm_parameter_count": 1 if model.qk_norm_sharing == "global" else model.num_layers * model.num_heads,
        "attention_score_formula": "exp(gamma) * <q, k> / (||q|| ||k||), gamma learned, |score| <= exp(gamma)",
    }


def _serializable(array):
    if array.ndim == 0:
        return json_number(array)
    return [_serializable(value) for value in array]


def quadratic_coefficient_report(params, config) -> dict:
    """Record both optimizer parameters and the polynomial they currently define."""
    raw = np.asarray(jax.device_get(params["quadratic_coefficients"][...]), dtype=np.float64)
    first, second = raw[..., 0], raw[..., 1]
    if config.model.quadratic_mode == "positive":
        effective = np.stack((0.5 * (1.0 + second ** 2), first * second, 0.5 * first ** 2), axis=-1)
        names = ["a", "b"]
    else:
        effective = np.stack((np.ones_like(first), first, second), axis=-1)
        names = ["b", "c"]
    return {
        "raw_parameter_names": names,
        "raw": _serializable(raw),
        "effective_coefficient_names": ["constant", "linear", "quadratic"],
        "effective": _serializable(effective),
        "finite": bool(np.all(np.isfinite(raw)) and np.all(np.isfinite(effective))),
    }


COEFFICIENT_NAMES = ("constant", "linear", "quadratic", "cubic", "quartic")


def _coefficient_name(order: int) -> str:
    return COEFFICIENT_NAMES[order] if order < len(COEFFICIENT_NAMES) else f"degree_{order}"


def polynomial_coefficient_report(params, config) -> dict:
    """Record the learned coefficients c_0..c_m, shared ([m+1]) or per layer and head ([L, H, m+1]).

    A sum-of-squares kernel records its square factors as the raw parameters and the
    coefficients of q1^2 + q2^2 as the effective ones.
    """
    if has_sum_of_squares_kernel(config.model):
        from scaffolds.transformer.attention.nonnegative_polynomial import (
            effective_coefficients_numpy, factor_names, static_square_factors,
        )

        stored = params["polynomial_square_factors"][...]
        raw = np.asarray(jax.device_get(stored), dtype=np.float64)
        power = getattr(config.model, "attention_coefficient_input_power", 0)
        core_degree = config.model.attention_degree - power
        parameterization = getattr(config.model, "attention_static_sos_parameterization", "direct")
        raw_names = factor_names(core_degree)
        factors = np.asarray(jax.device_get(static_square_factors(
            stored, core_degree, parameterization=parameterization)), dtype=np.float64)
        if parameterization == "relative_taylor":
            raw_names = [f"relative_{name}" for name in raw_names]
        effective = effective_coefficients_numpy(factors, core_degree)
        if power:
            effective = np.concatenate((np.zeros((*effective.shape[:-1], 1)), effective), axis=-1)
    elif has_rational_kernel(config.model):
        from scaffolds.transformer.attention.rational_polynomial import (
            denominator_argument, denominator_constant, denominator_degree, denominator_names,
            denominator_parameterization, expanded_denominator,
        )

        # Numerator a_0..a_m, then the denominator's parameters; effective values are
        # a_0..a_m followed by the expanded denominator's b_1..b_d, from b_0 when learned.
        form, constant = denominator_parameterization(config.model), denominator_constant(config.model)
        numerator = np.asarray(jax.device_get(params["polynomial_coefficients"][...]), dtype=np.float64)
        stored = jax.device_get(params[denominator_argument(config.model)][...])
        denominator = np.asarray(stored, dtype=np.float64)
        raw = np.concatenate([numerator, denominator], axis=-1)
        raw_names = ([f"a{order}" for order in range(numerator.shape[-1])]
                     + denominator_names(denominator_degree(config.model), form, constant))
        expanded = np.asarray(expanded_denominator(jnp.asarray(stored), form, constant), dtype=np.float64)
        effective = np.concatenate([numerator, expanded if constant == "learned" else expanded[..., 1:]], axis=-1)
    else:
        raw = np.asarray(jax.device_get(params["polynomial_coefficients"][...]), dtype=np.float64)
        from scaffolds.transformer.attention.parameters import coefficient_coordinates
        orders = coefficient_coordinates(config.model)
        raw_names = [f"c{order}" for order in (range(raw.shape[-1]) if orders is None else orders)]
        effective = raw
        if orders is not None:
            effective = np.zeros((*raw.shape[:-1], config.model.attention_degree + 1), dtype=np.float64)
            effective[..., list(orders)] = raw
        if getattr(config.model, "attention_coefficient_scale", "none") == "factorial":
            effective = effective / np.asarray([math.factorial(order) for order in range(effective.shape[-1])], np.float64)
    if has_rational_kernel(config.model):
        from scaffolds.transformer.attention.rational_polynomial import denominator_constant, denominator_degree

        degree = config.model.attention_degree
        first = 0 if denominator_constant(config.model) == "learned" else 1
        names = ([f"numerator_{_coefficient_name(order)}" for order in range(degree + 1)]
                 + [f"denominator_{_coefficient_name(order)}" for order in range(first, denominator_degree(config.model) + 1)])
    else:
        names = [_coefficient_name(order) for order in range(effective.shape[-1])]
    return {
        "raw_parameter_names": raw_names,
        "raw": _serializable(raw),
        "effective_coefficient_names": names,
        "effective": _serializable(effective),
        "finite": bool(np.all(np.isfinite(raw)) and np.all(np.isfinite(effective))),
    }



def query_coefficient_report(params, raw_layers, *, amplitude_scale="none", coefficient_scale="none",
                             readout_scale=1.0, activation="tanh", orders=None,
                             parameterization="direct", input_power=0, zero_constant=False) -> dict:
    """Summarize actual input-dependent coefficients on the pinned diagnostic sample.

    Projection biases are explicitly named; they are never presented as the
    effective coefficients. Summary arrays have shape [layers,heads,degree+1].
    """
    bias = (np.asarray(jax.device_get(params["query_polynomial_bias"][...]), dtype=np.float64)
            if "query_polynomial_bias" in params else None)
    kernel = np.asarray(jax.device_get(params["query_polynomial_kernel"][...]), dtype=np.float64)
    amplitude = (np.asarray(jax.device_get(params["query_polynomial_amplitude"][...]), dtype=np.float64)
                 if "query_polynomial_amplitude" in params else None)
    mixing = (np.asarray(jax.device_get(params["query_polynomial_mixing"][...]), dtype=np.float64)
              if "query_polynomial_mixing" in params else None)
    inner_bias = (np.asarray(jax.device_get(params["query_polynomial_tanh_bias"][...]), dtype=np.float64)
                  if "query_polynomial_tanh_bias" in params else None)
    key_amplitude = (np.asarray(jax.device_get(params["key_polynomial_amplitude"][...]), dtype=np.float64)
                     if "key_polynomial_amplitude" in params else None)
    summaries = {
        statistic: np.stack([layer[f"query_coefficient_{statistic}"] for layer in raw_layers])
        for statistic in ("mean", "std", "min", "max")
    }
    report = {
        "conditioning": "query",
        "sample": "fixed_diagnostic_sample",
        "effective_coefficient_names": [_coefficient_name(r) for r in range(summaries["mean"].shape[-1])],
        "effective_summary": {name: _serializable(values) for name, values in summaries.items()},
        **({"projection_bias": _serializable(bias)} if bias is not None else {}),
        "projection_kernel_l2": _serializable(np.linalg.norm(kernel, axis=-2)),
        "finite": bool((bias is None or np.isfinite(bias).all()) and np.isfinite(kernel).all()
                       and (amplitude is None or np.isfinite(amplitude).all())
                       and (mixing is None or np.isfinite(mixing).all())
                       and (inner_bias is None or np.isfinite(inner_bias).all())
                       and all(np.isfinite(values).all() for values in summaries.values())),
    }
    if "query_exp_gate_kernel" in params:
        exp_kernel = np.asarray(jax.device_get(params["query_exp_gate_kernel"][...]), dtype=np.float64)[..., 0]
        exp_bias = np.asarray(jax.device_get(params["query_exp_gate_bias"][...]), dtype=np.float64)[..., 0]
        exp_summaries = {stat: np.stack([layer[f"query_exp_gate_{stat}"] for layer in raw_layers])
                         for stat in ("mean", "std", "min", "max")}
        report.update(exp_gate_summary={k: _serializable(v) for k, v in exp_summaries.items()},
                      exp_gate_projection_kernel_l2=_serializable(np.linalg.norm(exp_kernel, axis=-1)),
                      exp_gate_projection_bias=_serializable(exp_bias))
        report["finite"] &= bool(np.isfinite(exp_kernel).all() and np.isfinite(exp_bias).all()
                                 and all(np.isfinite(v).all() for v in exp_summaries.values()))
    if parameterization == "sum_of_squares":
        core_degree = summaries["mean"].shape[-1] - 1 - input_power
        report.update(parameterization=parameterization, input_power=input_power,
                      core_degree=core_degree,
                      generator_axis="square factor index, not expanded polynomial order",
                      effective_coefficient_formula="p_t(z) = sum_r c_r(x_t) z^r; c_r already include factorial scaling")
    if zero_constant:
        if parameterization == "sum_of_squares":
            labels = ([f"U{r}" for r in range(1, core_degree // 2 + 1)]
                      + [f"V{r}" for r in range(1, core_degree // 2)])
        else:
            labels = [f"r{r}" for r in orders]
        report.update(zero_constant=True, generator_coordinate_labels=labels,
                      structural_zero_orders=[0, 1] if parameterization == "sum_of_squares" else [0])
    if amplitude is not None:
        report.update(activation=activation, modulation_amplitude=_serializable(amplitude))
        if amplitude_scale == "factorial":
            factorials = np.asarray([math.factorial(r) for r in
                                     (range(amplitude.shape[-1]) if orders is None else orders)], dtype=np.float64)
            report.update(modulation_amplitude_scale="1/r!",
                          effective_modulation_amplitude=_serializable(amplitude / factorials))
    if activation in ("sigmoid", "pure_tanh"):
        report.update(activation=activation)
        if mixing is None and amplitude_scale == "factorial":
            report[f"{activation}_feature_scale"] = "1/r!"
    if mixing is not None:
        report.update(activation=activation, readout="dense", modulation_mixing=_serializable(mixing),
                      modulation_mixing_axes=["layer", "head", "output_order", "feature"])
        effective_mixing = mixing * readout_scale
        if amplitude_scale == "factorial":
            factorials = np.asarray([math.factorial(r) for r in range(mixing.shape[-2])], dtype=np.float64)
            report.update(modulation_amplitude_scale="1/r!",
                          effective_modulation_mixing=_serializable(effective_mixing / factorials[:, None]))
        elif readout_scale != 1.0:
            report["effective_modulation_mixing"] = _serializable(effective_mixing)
        if readout_scale != 1.0:
            report["readout_scale"] = readout_scale
    if coefficient_scale == "factorial":
        factorials = np.asarray([math.factorial(r) for r in
                                 (range(bias.shape[-1]) if orders is None else orders)], dtype=np.float64)
        report.update(projection_bias_scale="1/r!", effective_projection_bias=_serializable(bias / factorials))
    if orders is not None:
        report["stored_parameter_orders"] = list(orders)
    if inner_bias is not None:
        report["tanh_bias"] = _serializable(inner_bias)
    if key_amplitude is not None:
        key_kernel = np.asarray(jax.device_get(params["key_polynomial_kernel"][...]), dtype=np.float64)
        key_summaries = {
            statistic: np.stack([layer[f"key_factor_{statistic}"] for layer in raw_layers])
            for statistic in ("mean", "std", "min", "max")
        }
        report["key_factors"] = {
            "formula": "1 + a_k*tanh(x_i W_k)",
            "effective_summary": {name: _serializable(values) for name, values in key_summaries.items()},
            "amplitude": _serializable(key_amplitude),
            "projection_kernel_l2": _serializable(np.linalg.norm(key_kernel, axis=-2)),
        }
        report["finite"] = bool(report["finite"] and np.isfinite(key_amplitude).all() and np.isfinite(key_kernel).all()
                                and all(np.isfinite(values).all() for values in key_summaries.values()))
    return report


def b1_report(params, raw_layers, model) -> dict:
    """Per-head scalar gate or signed affine coefficients and retrieval support."""
    def stack(name):
        return np.stack([layer["b1_" + name] for layer in raw_layers])

    summary = {key: stack("coefficient_" + key) for key in ("mean", "std", "min", "max")}
    kernel = np.asarray(jax.device_get(params["b1_kernel"][...]), dtype=np.float64)
    arrays = {
        "kernel_l2": np.linalg.norm(kernel, axis=-2),
        "bias": np.asarray(jax.device_get(params["b1_bias"][...])),
        "output_rms": stack("output_rms"),
    }
    names = {"degree8": ["a1"], "full": ["a1", "a2"], "gated_softmax": ["gate"]}
    report = {
        "kind": model.attention_b1,
        "sample": "fixed_diagnostic_sample",
        "axes": ["layer", "head", "coefficient"],
        "effective_coefficient_names": ["a8", "a1"] if model.attention_b1 in BEA_MODES else names[model.attention_b1],
        "effective_summary": {key: _float32_serializable(values) for key, values in summary.items()},
    }
    if model.attention_b1 != "gated_softmax":
        if model.attention_b1 not in BEA_MODES:
            arrays["cutoff"] = stack("cutoff")
        arrays.update({key: stack(key) for key in ("active_fraction", "singleton_fraction")})
        report["support"] = ("active_fraction counts causal pairs with u > 0, singleton_fraction counts "
                             "queries with one such key, each as a fraction of its total per layer and head")
    report.update({key: _float32_serializable(values) for key, values in arrays.items()})
    report["finite"] = all(np.isfinite(values).all() for values in (*arrays.values(), *summary.values()))
    return report


def band_normalization_report(params) -> dict:
    """Store the individual FP32 exponents, even for a band whose mixing weight is zero."""
    theta = params["b1_theta"][...].astype(jnp.float32)
    raw, alpha = jax.device_get((theta, jax.nn.sigmoid(4. * theta)))
    return {
        "axes": ["layer", "head", "band"],
        "powers": [8, 1],
        "raw_parameter_names": ["theta_8", "theta_1"],
        "raw": _float32_serializable(raw),
        "effective_coefficient_names": ["alpha_8", "alpha_1"],
        "effective": _float32_serializable(alpha),
        "finite": bool(np.isfinite(raw).all() and np.isfinite(alpha).all()),
    }


def score_mlp_report(params, raw_layers, model) -> dict:
    """Learned unit constants and their actual amplitudes/offsets on the diagnostic sample.

    For conventional units, the effective amplitude includes the 1/sqrt(J) readout
    scale and is constant over tokens. The output bias has its own [layer, head, 1]
    entry. Historical dynamic readouts retain their projection-kernel summary.
    """
    from scaffolds.transformer.attention.score_mlp import (
        AMPLITUDE_BIAS, AMPLITUDE_KERNEL, OFFSET_BIAS, OFFSET_KERNEL, OUTPUT_BIAS, SLOPE,
    )

    get = lambda name: np.asarray(jax.device_get(params[name][...]), dtype=np.float64)
    architecture = getattr(model, "attention_score_mlp_architecture", "dynamic_readout")
    conventional = architecture == "conventional"
    slope, amplitude_bias, offset_bias = get(SLOPE), get(AMPLITUDE_BIAS), get(OFFSET_BIAS)
    offset_kernel = get(OFFSET_KERNEL)
    width = slope.shape[-1]
    summaries = {statistic: np.concatenate([
        np.stack([np.asarray(layer[f"score_mlp_{name}_{statistic}"], np.float64) for layer in raw_layers])
        for name in ("amplitude", "offset")], axis=-1) for statistic in ("mean", "std", "min", "max")}
    arrays = [slope, amplitude_bias, offset_bias, offset_kernel, *summaries.values()]
    report = {
        "kind": "score_mlp",
        "architecture": architecture,
        "form": model.attention_score_mlp_form,
        "activation": model.attention_score_mlp_activation,
        "width": width,
        "formula": ("b_out + sum_j a_j SiLU(w_j s + x_t U_j + b_j) / sqrt(J)" if conventional else
                    "a_j(x_t) = alpha_j + x_t A_j, b_j(x_t) = beta_j + x_t B_j; unit j adds a_j SiLU(w_j s + b_j)"),
        "sample": "fixed_diagnostic_sample",
        "axes": ["layer", "head", "unit"],
        "effective_coefficient_names": [f"a{unit}" for unit in range(width)] + [f"b{unit}" for unit in range(width)],
        "effective_summary": {name: _serializable(values) for name, values in summaries.items()},
        "slope": _serializable(slope),
        "amplitude_bias": _serializable(amplitude_bias),
        "offset_bias": _serializable(offset_bias),
        "offset_kernel_l2": _serializable(np.linalg.norm(offset_kernel, axis=-2)),
    }
    if conventional:
        output_bias = get(OUTPUT_BIAS)
        arrays.append(output_bias)
        report.update(readout_weight=_serializable(amplitude_bias), readout_scale=1 / math.sqrt(width),
                      output_bias=_serializable(output_bias))
    else:
        amplitude_kernel = get(AMPLITUDE_KERNEL)
        arrays.append(amplitude_kernel)
        report["amplitude_kernel_l2"] = _serializable(np.linalg.norm(amplitude_kernel, axis=-2))
    report["finite"] = bool(all(np.isfinite(values).all() for values in arrays))
    return report


def coefficient_input_report(raw_layers, model) -> dict:
    """Token summaries of actual generator inputs, before any SoS expansion."""
    def stack(key):
        return np.stack([np.asarray(layer[key], np.float32) for layer in raw_layers])

    arrays = {key: stack(key) for key in raw_layers[0]
              if key.startswith(("coefficient_input_", "coefficient_projection_", "coefficient_tanh_"))}
    finite = all(np.isfinite(value).all() for value in arrays.values())
    total_degree = model.attention_degree
    input_power = getattr(model, "attention_coefficient_input_power", 0)
    degree = total_degree - input_power
    labels = ([f"U{r}" for r in range(degree // 2 + 1)]
              + [f"V{r}" for r in range(degree // 2)]) if model.attention_coefficient_parameterization == "sum_of_squares" else [f"r{r}" for r in range(degree + 1)]
    from scaffolds.transformer.attention.input_dependent import COEFFICIENT_INPUT_L2_EPS
    source = getattr(model, "attention_coefficient_input_source", "post_rmsnorm")
    before_definition = ("raw attention input before shared pre-attention RMSNorm"
                         if source == "pre_rmsnorm" else
                         "pre-attention RMSNorm activation including learned channel gains")
    formula = (
        "x_hat = h / max(||h||_2, epsilon); z_j = W_j^T x_hat; h is the raw attention input "
        "before shared pre-attention RMSNorm; no RMSNorm channel gain enters the coefficient generator"
        if source == "pre_rmsnorm" else
        "x_hat = x / max(||x||_2, epsilon); z_j = W_j^T x_hat; x includes the pre-attention RMSNorm channel gains")
    if model.attention_coefficient_sigmoid_bias_initial != "none":
        labels = [f"r{r}" for r in (model.attention_coefficient_orders or range(degree + 1))]
        formula = formula.replace("z_j = W_j^T x_hat", "z_j = W_j^T x_hat + b_j")
        feature_stats = {
            "saturation_sigmoid_tail_thresholds": [.01, .99],
            "saturation_fraction": _float32_serializable(arrays["coefficient_projection_sigmoid_saturation_fraction"]),
            "mean_sigmoid_derivative": _float32_serializable(arrays["coefficient_projection_sigmoid_derivative_mean"]),
        }
    else:
        feature_stats = {
            "saturation_absolute_tanh_threshold": .99,
            "saturation_fraction": _float32_serializable(arrays["coefficient_tanh_saturation_fraction"]),
            "mean_tanh_derivative": _float32_serializable(arrays["coefficient_tanh_derivative_mean"]),
        }
    return {
        "source": source,
        "normalization": model.attention_coefficient_input_normalization,
        "epsilon": COEFFICIENT_INPUT_L2_EPS,
        "formula": formula,
        "input_norm_definitions": {"before": before_definition, "after": "unit-L2 coefficient-generator input"},
        "sample": "fixed_diagnostic_sample", "sample_forward_backend": model.attention_backend,
        "projection_dtype": "float32", "projection_precision": "HIGHEST",
        "coordinate_labels": labels,
        "core_degree": degree, "total_degree": total_degree, "input_power": input_power,
        "coordinate_definition": "SoS factor generator" if model.attention_coefficient_parameterization == "sum_of_squares" else "polynomial coefficient order",
        "input_norm_axes": ["layer"], "projection_axes": ["layer", "head", "generator_coordinate"],
        "input_norms": {kind: {stat: _float32_serializable(arrays[f"{prefix}_{stat}"])
                              for stat in ("mean", "std", "min", "max")}
                        for kind, prefix in (("before", "coefficient_input_raw_l2"), ("after", "coefficient_input_l2"))},
        "projection_summary": {stat: _float32_serializable(arrays[f"coefficient_projection_{stat}"])
                               for stat in ("mean", "std", "min", "max")},
        **feature_stats,
        "finite": finite,
    }


def _float32_serializable(array):
    """_serializable at FP32 precision: each value's shortest round-trip FP32 decimal, which
    halves the JSON of FP32 statistics without losing any of their information."""
    if array.ndim == 0:
        value = np.float32(array)
        return float(str(value)) if np.isfinite(value) else json_number(value)
    return [_float32_serializable(value) for value in array]


def coefficient_gate_report(params, raw_layers, gate: str = "sigmoid") -> dict:
    """Per-order coefficient gates on the pinned diagnostic sample, arrays [layers, heads, degree+1].

    The coefficient report's effective_summary describes the gated c~ = 2 g c (GDN: alpha c).
    A small gate alone does not show suppression, because c can compensate: read the gate, the
    ungated c, c~ and the contributions together. The log tilt (log g_r - mean_r log g_r)
    ignores a factor shared by all orders, which per-head output RMSNorm cancels. Only nonfinite
    gate parameters or gates are issues; contributions are measurements. Values are stored at
    the FP32 precision in which they are computed and stored.
    """
    get = lambda name: np.asarray(jax.device_get(params[name][...]), dtype=np.float32)
    stack = lambda name: np.stack([np.asarray(layer[f"coefficient_gate_{name}"], dtype=np.float32)
                                   for layer in raw_layers])
    kernel = get("query_polynomial_gate_kernel")
    gates = {statistic: stack(statistic) for statistic in ("mean", "std", "min", "max")}
    tilt = {statistic: stack(f"log_tilt_{statistic}") for statistic in ("mean", "std")}
    ungated = {statistic: stack(f"ungated_{statistic}") for statistic in ("mean", "std")}
    contributions = {statistic: stack(f"contribution_{statistic}") for statistic in ("rms", "abs_mean", "row_share")}
    if gate == "gdn":
        log_rate, dt_bias = get("query_polynomial_gate_log_rate"), get("query_polynomial_gate_dt_bias")
        with np.errstate(over="ignore"):
            rate, softplus_dt_bias = np.exp(log_rate), np.logaddexp(np.float32(0), dt_bias)
        parameters = {"gate_rate_exp_A_log": _float32_serializable(rate),
                      "gate_softplus_dt_bias": _float32_serializable(softplus_dt_bias)}
        arrays = (kernel, log_rate, dt_bias)
        formula = "c~_r(x_t) = alpha_r(x_t) c_r(x_t), alpha_r(x_t) = exp(-exp(A_log_r) softplus(x_t w_r + dt_bias_r))"
    elif gate == "sigmoid":
        bias = get("query_polynomial_gate_bias")
        parameters, arrays = {"gate_bias": _float32_serializable(bias)}, (kernel, bias)
        formula = "c~_r(x_t) = 2 g_r(x_t) c_r(x_t), g_r(x_t) = sigmoid(x_t U_r + beta_r)"
    else:
        raise ValueError(f"Unknown attention coefficient gate: {gate!r}")
    return {
        "formula": formula + "; contribution c~_r(x_t) s_ti^r over causal pairs i <= t, with row_share its mean "
                   "share of each row's sum over orders of |contribution|; attention_kernel_abs_mean is the mean "
                   "|sum_r c~_r(x_t) s_ti^r| over the same pairs",
        "axes": ["layer", "head", "order"],
        "attention_kernel_abs_mean_axes": ["layer", "head"],
        "order_names": [_coefficient_name(r) for r in range(kernel.shape[-1])],
        **parameters,
        "gate_kernel_l2": _float32_serializable(np.linalg.norm(kernel.astype(np.float64), axis=-2)),
        "gate_summary": {name: _float32_serializable(values) for name, values in gates.items()},
        "gate_log_tilt_summary": {name: _float32_serializable(values) for name, values in tilt.items()},
        "ungated_coefficient_summary": {name: _float32_serializable(values) for name, values in ungated.items()},
        "contribution_summary": {name: _float32_serializable(values) for name, values in contributions.items()},
        "attention_kernel_abs_mean": _float32_serializable(stack("attention_kernel_abs_mean")),
        "finite": bool(all(np.isfinite(array).all() for array in arrays)
                       and all(np.isfinite(values).all() for values in gates.values())),
    }


def score_bias_report(params, raw_layers, config) -> dict:
    """Per-degree score biases on the pinned diagnostic sample: their parameters, the shifts beta_r, the
    biased scores z_r = s + beta_r with their histogram, the order terms T_r = c_r G_r z_r^r, and cancellation
    across orders. The blocked reference of the same kernel measures them, forward only. Arrays are
    [layers, heads, order] for r = 1..m (order terms: r = 0..m), histograms [layers, order, bin] pooled over
    heads, and cancellation [layers, heads], at FP32 precision. Measurements only: nonfinite parameters
    are the only issue. A positive z_r does not imply a positive weight, since the coefficients are signed."""
    from scaffolds.transformer.attention.score_bias import (
        AMPLITUDE, HISTOGRAM_EDGES, KEY_KERNEL, NEAR_ZERO, OFFSET, QUERY_KERNEL, parameter_names,
    )

    mode, degree = config.model.attention_score_bias, config.model.attention_degree
    arrays = {name: np.asarray(jax.device_get(params[name][...]), dtype=np.float32) for name in parameter_names(mode)}
    stack = lambda name: np.stack([np.asarray(layer[f"score_bias_{name}"], np.float64) for layer in raw_layers])
    serial = _float32_serializable
    pairs = stack("pair_count")[:, None, None]  # every head and order of a layer measures the same pairs

    def moments(prefix, count):
        mean = stack(f"{prefix}_sum") / count
        spread = np.sqrt(np.maximum(stack(f"{prefix}_sumsq") / count - mean ** 2, 0.0))
        return {"mean": serial(mean), "std": serial(spread), "min": serial(stack(f"{prefix}_min")),
                "max": serial(stack(f"{prefix}_max"))}

    parameters = {"offset_b": serial(arrays[OFFSET])}
    if AMPLITUDE in arrays:
        parameters["amplitude_a"] = serial(arrays[AMPLITUDE])
    for name, label in ((QUERY_KERNEL, "query_kernel_l2"), (KEY_KERNEL, "key_kernel_l2")):
        if name in arrays:
            parameters[label] = serial(np.linalg.norm(arrays[name].astype(np.float64), axis=-1))
    if mode == "static":
        beta = {"domain": "parameters: beta_r = b_r (parameters.offset_b)"}
    elif mode == "query":
        beta = {"domain": "tokens", **moments("beta", stack("beta_count")[:, None, None])}
    else:
        beta = {"domain": "causal_pairs", **moments("beta", pairs)}
    with np.errstate(divide="ignore", invalid="ignore"):
        cancellation = {
            "axes": ["layer", "head"],
            "pair_formula": "sum_r |T_r| / |sum_r T_r| over causal pairs whose kernel sum_r T_r is nonzero",
            "pair_mean": serial(stack("pair_cancellation_sum") / stack("pair_cancellation_count")),
            "pair_max": serial(stack("pair_cancellation_max")),
            "pair_zero_kernel_count": stack("pair_zero_kernel_count").astype(np.int64).tolist(),
            "value_formula": ("sum_r ||o_r|| / ||sum_r o_r||, o_r = sum_(i<=t) T_r(t,i) v_i, over rows whose "
                              "output is nonzero"),
            "value_mean": serial(stack("value_cancellation_sum") / stack("value_cancellation_count")),
            "value_max": serial(stack("value_cancellation_max")),
            "value_zero_output_count": stack("value_zero_output_count").astype(np.int64).tolist(),
        }
    return {
        "mode": mode,
        "sample": "fixed_diagnostic_sample",
        "axes": ["layer", "head", "order"],
        "orders": list(range(1, degree + 1)),
        "note": ("z_r = s_ti + beta_r(t,i) > 0 does not imply a positive weight: the coefficients c_r are signed; "
                 "measured by the blocked reference of the same kernel, forward only"),
        "parameters": parameters,
        "beta": beta,
        "shifted_score": {
            "domain": "causal_pairs",
            "causal_pair_count": int(stack("pair_count")[0]),
            **moments("z", pairs),
            "negative_fraction": serial(stack("z_negative_count") / pairs),
            "near_zero_fraction": serial(stack("z_near_zero_count") / pairs),
            "near_zero_threshold": NEAR_ZERO,
        },
        "shifted_score_histogram": {
            "axes": ["layer", "order", "bin"],
            "pooled_over": "heads",
            "edges": list(HISTOGRAM_EDGES),
            "bins": (f"underflow (z < {HISTOGRAM_EDGES[0]}), [e, e + 1) for each edge e < {HISTOGRAM_EDGES[-1]}, "
                     f"overflow (z >= {HISTOGRAM_EDGES[-1]})"),
            "counts": stack("z_histogram").astype(np.int64).tolist(),
        },
        "order_terms": {
            "axes": ["layer", "head", "order"],
            "orders": list(range(degree + 1)),
            "formula": ("T_r = c_r(x_t) G_r(t,i) (s_ti + beta_r(t,i))^r, T_0 = c_0(x_t) G_0(t,i), over causal "
                        "pairs; row_share is the mean over rows of each order's share of sum_r sum_i |T_r|"),
            "abs_mean": serial(stack("term_abs_sum") / pairs),
            "rms": serial(np.sqrt(stack("term_sumsq") / pairs)),
            "row_share": serial(stack("term_row_share_sum") / np.maximum(stack("term_row_count"), 1)[..., None]),
        },
        "cancellation": cancellation,
        "finite": bool(all(np.isfinite(array).all() for array in arrays.values())),
    }


def score_transform_report(raw_layers, config) -> dict:
    """The transformed polynomial input z = phi(s) on the pinned diagnostic sample, measured by the blocked
    reference of the same kernel (forward only): per layer and head [layers, heads], the raw scores' and the
    inputs' moments and extrema, the fraction of raw scores below zero, and the fraction of causal pairs at which
    the polynomial decreases in its input; per layer, histograms of s and z pooled over heads, on the score
    biases' edges. With the coefficient statistics (signs per order) they show whether the kernel is monotone
    where the scores fall. With a prefactor, W = f(s) p(z): the formula states f, and the decreasing fraction
    measures the polynomial factor p alone. Measurements only, at FP32 precision."""
    from scaffolds.transformer.attention.score_bias import HISTOGRAM_EDGES
    from scaffolds.transformer.attention.score_transform import FORMULAS, PREFACTOR_FORMULAS

    stack = lambda name: np.stack([np.asarray(layer[f"score_transform_{name}"], np.float64) for layer in raw_layers])
    serial = _float32_serializable
    pairs = stack("pair_count")[:, None]  # every head of a layer measures the same pairs

    def moments(prefix):
        mean = stack(f"{prefix}_sum") / pairs
        spread = np.sqrt(np.maximum(stack(f"{prefix}_sumsq") / pairs - mean ** 2, 0.0))
        return {"mean": serial(mean), "std": serial(spread), "min": serial(stack(f"{prefix}_min")),
                "max": serial(stack(f"{prefix}_max"))}

    def histogram(prefix, symbol):
        return {"axes": ["layer", "bin"], "pooled_over": "heads", "edges": list(HISTOGRAM_EDGES),
                "bins": (f"underflow ({symbol} < {HISTOGRAM_EDGES[0]}), [e, e + 1) for each edge e < "
                         f"{HISTOGRAM_EDGES[-1]}, overflow ({symbol} >= {HISTOGRAM_EDGES[-1]})"),
                "counts": stack(f"{prefix}_histogram").astype(np.int64).tolist()}

    transform = config.model.attention_score_transform
    prefactor = getattr(config.model, "attention_score_prefactor", "none")
    fixed_pointwise = (config.model.attention_degree == 1
                       and config.model.attention_fixed_coefficients == (0.0, 1.0)
                       and config.model.attention_coefficient_conditioning == "static")
    polynomial = "z_ti" if fixed_pointwise else "sum_r c_r(x_t) z_ti^r"
    if prefactor == "none":
        formula = f"W(t,i) = {polynomial}, {FORMULAS[transform]}"
        decreasing = ("dW/dz = 1, so the fixed pointwise kernel never decreases in z" if fixed_pointwise
                      else "dW/dz = sum_(r=1..m) r c_r(x_t) z_ti^(r-1) < 0, with each query's own coefficients")
    else:
        formula = (f"W(t,i) = f(s_ti) p(z_ti), p(z_ti) = {polynomial}, {FORMULAS[transform]}, "
                   f"{PREFACTOR_FORMULAS[prefactor]}")
        decreasing = ("dp/dz = 1, so the factor p(z) = z of W = f(s) p(z) never decreases in z" if fixed_pointwise
                      else "dp/dz = sum_(r=1..m) r c_r(x_t) z_ti^(r-1) < 0, with each query's own coefficients: the "
                           "polynomial factor of W = f(s) p(z) alone, without the prefactor f")
    return {
        "transform": transform,
        "formula": formula,
        "sample": "fixed_diagnostic_sample",
        "axes": ["layer", "head"],
        "note": "measured by the blocked reference of the same kernel, forward only, over causal pairs",
        "causal_pair_count": int(stack("pair_count")[0]),
        "raw_score": {**moments("raw"), "negative_fraction": serial(stack("raw_negative_count") / pairs)},
        "polynomial_input": moments("input"),
        "decreasing_fraction": serial(stack("decreasing_count") / pairs),
        "decreasing_formula": decreasing,
        "raw_score_histogram": histogram("raw", "s"),
        "polynomial_input_histogram": histogram("input", "z"),
    }


def spline_pieces(knots) -> list[str]:
    """The score ranges each B-spline piece evaluates; the end pieces include the continuation."""
    edges = ["-inf", *(f"{knot:g}" for knot in knots[1:-1]), "inf"]
    return [f"[{left}, {right})" if left != "-inf" else f"({left}, {right})" for left, right in zip(edges, edges[1:])]


def spline_layer_coverage(raw) -> dict:
    """One layer's pooled score coverage: the fraction each piece evaluates and outside the end knots."""
    pieces = np.asarray(raw["spline_piece_count"], dtype=np.float64)
    total = pieces.sum()
    coverage = {f"spline_piece_{index}_fraction": json_number(count / total)
                for index, count in enumerate(pieces.sum(axis=0))}
    coverage["spline_below_range_fraction"] = json_number(np.sum(raw["spline_below_range_count"]) / total)
    coverage["spline_above_range_fraction"] = json_number(np.sum(raw["spline_above_range_count"]) / total)
    return coverage


def spline_coverage_report(raw_layers, config) -> dict:
    """Per layer/head fractions of the measured causal scores each B-spline piece evaluates and of
    those outside [u_0, u_K] (polynomial continuation), with the per-head score extrema."""
    knots = list(config.model.attention_spline_knots)
    pieces = np.stack([np.asarray(layer["spline_piece_count"], np.float64) for layer in raw_layers])
    totals = pieces.sum(axis=-1)
    below = np.stack([np.asarray(layer["spline_below_range_count"], np.float64) for layer in raw_layers])
    above = np.stack([np.asarray(layer["spline_above_range_count"], np.float64) for layer in raw_layers])
    extrema = {name: np.stack([np.asarray(layer[f"spline_score_{name}"], np.float64) for layer in raw_layers])
               for name in ("min", "max")}
    return {
        "sample": "fixed_diagnostic_sample",
        "pieces": spline_pieces(knots),
        "knot_range": [knots[0], knots[-1]],
        "axes": ["layer", "head", "piece"],
        "causal_score_count": _serializable(totals),
        "piece_fraction": _serializable(pieces / totals[..., None]),
        "below_range_fraction": _serializable(below / totals),
        "above_range_fraction": _serializable(above / totals),
        "score_min": _serializable(extrema["min"]),
        "score_max": _serializable(extrema["max"]),
    }


def spline_coefficient_report(params, raw_layers, config) -> dict:
    """B-spline coefficients theta: static per layer/head, or the query generator's b, a, column
    norms of W, and the generated theta on the diagnostic sample ([layers, heads, basis])."""
    from scaffolds.transformer.attention.spline import basis_count

    get = lambda name: np.asarray(jax.device_get(params[name][...]), dtype=np.float64)
    names = [f"B{index}" for index in range(basis_count(config.model.attention_spline_knots,
                                                         config.model.attention_degree))]
    if config.model.attention_coefficient_conditioning != "query":
        theta = get("spline_coefficients")
        return {"basis": "bspline", "raw_parameter_names": names, "raw": _serializable(theta),
                "effective_coefficient_names": names, "effective": _serializable(theta),
                "finite": bool(np.isfinite(theta).all())}
    bias, amplitude, kernel = (get(name) for name in ("query_spline_bias", "query_spline_amplitude",
                                                      "query_spline_kernel"))
    summaries = {statistic: np.stack([np.asarray(layer[f"spline_coefficient_{statistic}"], np.float64)
                                      for layer in raw_layers]) for statistic in ("mean", "std", "min", "max")}
    return {
        "basis": "bspline",
        "conditioning": "query",
        "sample": "fixed_diagnostic_sample",
        "formula": "theta_j(x_t) = b_j + a_j*tanh(x_t W_j)",
        "effective_coefficient_names": names,
        "effective_summary": {name: _serializable(values) for name, values in summaries.items()},
        "projection_bias": _serializable(bias),
        "activation": "tanh",
        "modulation_amplitude": _serializable(amplitude),
        "projection_kernel_l2": _serializable(np.linalg.norm(kernel, axis=-2)),
        "finite": bool(np.isfinite(bias).all() and np.isfinite(amplitude).all() and np.isfinite(kernel).all()
                       and all(np.isfinite(values).all() for values in summaries.values())),
    }


SIGMOID_GATE_TEXT = ("log sigmoid(x_t w_f + b_f) per layer/head, with the Forgetting Transformer's initialization "
                     "w_f ~ N(0, 0.02^2), b_f = 0")
FIXED_ALIBI_TEXT = "m_h = 2^(-8 h / H) for head h = 1..H, ALiBi's slopes fixed in every layer (no parameters)"


def forget_gate_report(params, raw_layers, *, form: str = "input", conditioning: str = "query",
                       rate_activation: str = "softplus", constant_rate: str = "learned",
                       mode: str = "cumulative") -> dict:
    """Forget gate rates exp(A_log), softplus(dt_bias), and log alpha on the diagnostic sample ([L,H],
    or [L,H,R] for per-order gates, whose formula names the decay ``mode``)."""
    get = lambda name: np.asarray(jax.device_get(params[name][...]), dtype=np.float64)
    sample = {statistic: np.stack([np.asarray(layer[f"forget_gate_log_alpha_{statistic}"], np.float64)
                                   for layer in raw_layers]) for statistic in ("mean", "min", "max")}
    with np.errstate(divide="ignore"):
        half_life = np.log(0.5) / sample["mean"]
    if form == "constant" and constant_rate == "fixed":
        from scaffolds.transformer.attention.forget_gate import alibi_log_rate

        # The model's FP32 log rates, the same in every layer; nothing is trained.
        rate = np.broadcast_to(np.exp(np.asarray(alibi_log_rate(sample["mean"].shape[-1]), np.float64)[:, 0]),
                               sample["mean"].shape)
        return {
            "formula": "log alpha_t = -m_h, " + FIXED_ALIBI_TEXT + "; weights decay as exp(-m_h (t - i))",
            "fixed_rate": _serializable(rate),
            "log_alpha_sample": {name: _serializable(values) for name, values in sample.items()},
            "mean_half_life_tokens": _serializable(half_life),
            "finite": bool(all(np.isfinite(values).all() for values in sample.values())),
        }
    if conditioning == "none":
        # One rate per layer and head (and order) that reads no token: the parameters give it exactly.
        rate = np.exp(get("forget_gate_log_rate")[..., 0])
        dt = np.logaddexp(0.0, get("forget_gate_dt_bias")[..., 0])
        decay = rate * dt
        with np.errstate(divide="ignore"):
            half_lives = np.log(2.0) / decay
        per_order = decay.ndim == 3
        return {
            "formula": ("log alpha_r = -exp(A_log_r) softplus(dt_bias_r), read from no token; degree-r weight "
                        "multiplied by exp(-(t-i) lambda_r)" if per_order else
                        "log alpha = -exp(A_log) softplus(dt_bias), read from no token; weights multiplied by "
                        "exp(-(t-i) lambda)"),
            **({"axes": ["layer", "head", "polynomial_order"]} if per_order else {}),
            "rate_exp_A_log": _serializable(rate),
            "softplus_dt_bias": _serializable(dt),
            "decay_rate": _serializable(decay),
            "half_life_tokens": _serializable(half_lives),
            "log_alpha_sample": {name: _serializable(values) for name, values in sample.items()},
            "mean_half_life_tokens": _serializable(half_life),
            "finite": bool(np.isfinite(decay).all() and all(np.isfinite(values).all() for values in sample.values())),
        }
    if form == "sigmoid":
        bias, kernel = get("forget_gate_bias")[..., 0], get("forget_gate_kernel")
        return {
            "formula": "log alpha_t = log sigmoid(x_t w_f + b_f) (Forgetting Transformer)",
            "bias": _serializable(bias),
            "sigmoid_bias": _serializable(1.0 / (1.0 + np.exp(-bias))),
            "kernel_l2": _serializable(np.linalg.norm(kernel, axis=-1)),
            "log_alpha_sample": {name: _serializable(values) for name, values in sample.items()},
            "mean_half_life_tokens": _serializable(half_life),
            "finite": bool(np.isfinite(bias).all() and np.isfinite(kernel).all()
                           and all(np.isfinite(values).all() for values in sample.values())),
        }
    rate = np.exp(get("forget_gate_log_rate")[..., 0])
    if form == "constant":
        return {
            "formula": "log alpha_t = -exp(A_log); weights decay as exp(-exp(A_log) (t - i))",
            "rate_exp_A_log": _serializable(rate),
            "log_alpha_sample": {name: _serializable(values) for name, values in sample.items()},
            "mean_half_life_tokens": _serializable(half_life),
            "finite": bool(np.isfinite(rate).all() and all(np.isfinite(values).all() for values in sample.values())),
        }
    bias, kernel = get("forget_gate_dt_bias")[..., 0], get("forget_gate_kernel")
    dt = np.exp(-np.logaddexp(0.0, -bias)) if rate_activation == "sigmoid" else np.logaddexp(0.0, bias)
    report = {
        "formula": f"log alpha_t = -exp(A_log) {rate_activation}(x_t w_alpha + dt_bias)",
        "rate_exp_A_log": _serializable(rate),
        f"{rate_activation}_dt_bias": _serializable(dt),
        "kernel_l2": _serializable(np.linalg.norm(kernel, axis=-1)),
        "log_alpha_sample": {name: _serializable(values) for name, values in sample.items()},
        "mean_half_life_tokens": _serializable(half_life),
        "finite": bool(np.isfinite(rate).all() and np.isfinite(bias).all() and np.isfinite(dt).all()
                       and np.isfinite(kernel).all() and all(np.isfinite(values).all() for values in sample.values())),
    }
    if conditioning == "query_key":
        key_kernel = get("forget_gate_key_kernel")
        report.update(formula="log alpha_ti = -exp(A_log) softplus(x_t w_query + x_i w_key + dt_bias)",
                      sample_domain="all causal query-key pairs in the diagnostic sample, including diagonal",
                      key_kernel_l2=_serializable(np.linalg.norm(key_kernel, axis=-1)))
        report["finite"] = bool(report["finite"] and np.isfinite(key_kernel).all())
    if kernel.ndim == 4 and mode == "cumulative":
        report["axes"] = ["layer", "head", "polynomial_order"]
        report["formula"] = ("log alpha_tr = -exp(A_log_r) softplus(x_t w_alpha_r + dt_bias_r); degree-r weight "
                             "multiplied by prod_(j=i+1..t) alpha_jr")
    elif kernel.ndim == 4:
        report["axes"] = ["layer", "head", "polynomial_order"]
        report["formula"] = ("log alpha_tir = -exp(A_log_r) softplus(x_t w_query_r + "
                             + ("x_i w_key_r + " if conditioning == "query_key" else "")
                             + "dt_bias_r); degree-r weight multiplied by exp((t-i) log alpha_tir)")
    return report


def qk_norm_scale_report(params, config) -> dict:
    """Record the log scales gamma and the score bounds exp(gamma), shared ([1]) or per layer and head ([L, H, 1])."""
    raw = np.asarray(jax.device_get(params["qk_norm_log_scale"][...]), dtype=np.float64)
    with np.errstate(over="ignore"):
        effective = np.exp(raw)
    return {
        "raw_parameter_names": ["gamma"],
        "raw": _serializable(raw),
        "effective_coefficient_names": ["alpha"],
        "effective": _serializable(effective),
        "finite": bool(np.all(np.isfinite(raw)) and np.all(np.isfinite(effective))),
    }


def qk_norm_gain_report(params) -> dict:
    """Keep every Q/K gain, with the final axis distinguishing Q from K."""
    gains = np.stack([np.asarray(jax.device_get(params[name][...]), dtype=np.float64)
                      for name in ("qk_norm_q_gain", "qk_norm_k_gain")], axis=-1)
    return {
        "raw_parameter_names": ["g_Q", "g_K"],
        "raw": _serializable(gains),
        "effective_coefficient_names": ["g_Q", "g_K"],
        "effective": _serializable(gains),
        "axes": ["layer", "channel", "query_or_key"],
        "finite": bool(np.all(np.isfinite(gains))),
    }


def qk_norm_token_scale_report(params, raw_layers) -> dict:
    """Per-token gate amplitudes a_h ([L,H,1]) and the realized log scale delta on the diagnostic sample."""
    amplitude = np.asarray(jax.device_get(params["qk_norm_token_scale_amplitude"][...]), dtype=np.float64)
    kernel = np.asarray(jax.device_get(params["qk_norm_token_scale_kernel"][...]), dtype=np.float64)
    sample = {statistic: np.stack([np.asarray(layer[f"token_scale_log_delta_{statistic}"], np.float64)
                                   for layer in raw_layers]) for statistic in ("mean", "std", "min", "max")}
    return {
        "formula": "delta_th = a_h cos(w_h, x_t); query scale exp(gamma_h + delta_th)",
        "raw_parameter_names": ["a_h"],
        "raw": _serializable(amplitude),
        "effective_coefficient_names": ["a_h"],
        "effective": _serializable(amplitude),
        "axes": ["layer", "head", "scalar"],
        "kernel_l2": _serializable(np.linalg.norm(kernel, axis=-1)),
        "log_delta_sample": {name: _serializable(values) for name, values in sample.items()},
        "finite": bool(np.isfinite(amplitude).all() and np.isfinite(kernel).all()
                       and all(np.isfinite(values).all() for values in sample.values())),
    }


def qk_norm_head_scale_report(params) -> dict:
    """Independent score multipliers on top of the retained RMSNorm gains."""
    raw = np.asarray(jax.device_get(params["qk_norm_head_log_scale"][...]), dtype=np.float64)
    with np.errstate(over="ignore"):
        effective = np.exp(raw)
    return {
        "raw_parameter_names": ["gamma_h"],
        "raw": _serializable(raw),
        "effective_coefficient_names": ["alpha_h"],
        "effective": _serializable(effective),
        "axes": ["layer", "head", "scalar"],
        "finite": bool(np.isfinite(raw).all() and np.isfinite(effective).all()),
    }


def fixed_diagnostic_sample(config, *, validated_manifest=None):
    """Read only the first held-out record, with an independent iterator."""
    sample = next(make_eval_iterator(
        replace(config.data, batch_size=1), validated_manifest=validated_manifest,
    ))
    sample = np.asarray(sample, dtype=np.int32)
    provenance = {
        "selection": "first_heldout_sequence",
        "source": config.data.source,
        "sequence_index": 0,
        "num_sequences": 1,
        "prediction_tokens": config.data.sequence_length - 1,
        "record_sha256": hashlib.sha256(sample.astype("<i4").tobytes()).hexdigest(),
        "diagnostic_pass_contributes_to_validation_loss": False,
    }
    if config.data.source == "packed":
        provenance.update({
            "eval_manifest": config.data.eval_manifest,
            "eval_manifest_sha256": manifest_fingerprint(config.data.eval_manifest),
        })
    else:
        provenance["synthetic_shuffle_seed"] = config.data.shuffle_seed + 1
    return sample, provenance


@nnx.jit
def _diagnostic_step(graphdef, params, inputs):
    model = nnx.merge(graphdef, params)
    _, diagnostics = model(inputs, deterministic=True, return_diagnostics=True)
    return diagnostics


@partial(nnx.jit, static_argnums=(3,))
def _mapped_diagnostic_step(graphdef, params, inputs, device):
    from scaffolds.transformer.training.distributed import single_device_call

    return single_device_call(partial(_diagnostic_step, graphdef), params, inputs, device=device)


def json_number(value):
    """Keep failure reports valid JSON even when device results are nonfinite."""
    number = float(value)
    if math.isfinite(number):
        return number
    if math.isnan(number):
        return "NaN"
    return "Infinity" if number > 0 else "-Infinity"


def attention_diagnostics(state, config, sample, provenance) -> dict:
    # Training parameters may have replicated NamedSharding. Explicitly place
    # this one-sequence check on one device to avoid ambiguous output sharding.
    device = jax.local_devices()[0]
    params = jax.tree.map(lambda value: jax.device_put(value, device), state.params)
    inputs = jax.device_put(jnp.asarray(sample[:, :-1], dtype=jnp.int32), device)
    raw_layers = jax.device_get(
        _mapped_diagnostic_step(state.graphdef, params, inputs, device)
        if jax.local_device_count() > 1 else _diagnostic_step(state.graphdef, params, inputs)
    )
    layers, issues = [], []
    for index, raw in enumerate(raw_layers):
        layer = {"layer": index}
        for name, value in raw.items():
            if name.startswith(("query_coefficient_", "query_exp_gate_", "key_factor_", "forget_gate_", "token_scale_",
                                "coefficient_gate_", "coefficient_input_", "coefficient_projection_",
                                "coefficient_tanh_", "spline_", "score_bias_", "score_transform_", "score_mlp_",
                                "b1_")):
                continue  # Per-head/order arrays are summarized in the coefficient report.
            number = float(value)
            layer[name] = int(number) if name.endswith("_count") and math.isfinite(number) else json_number(number)
            diagnostic_only_sum = (not config.model.attention_normalization
                                   and name in UNNORMALIZED_MEASUREMENTS)
            if not math.isfinite(number) and not diagnostic_only_sum:
                issues.append(f"layer {index}: nonfinite {name}")
            elif name.startswith("invalid_") and number != 0:
                issues.append(f"layer {index}: {name}={int(number)}")
        if "spline_piece_count" in raw:
            layer.update(spline_layer_coverage(raw))
        sum_key = "normalizer_min" if config.model.attention_normalization else "weight_sum_min"
        positivity_fields = (() if config.model.attention_mechanism in ("gla", "gated_deltanet")
                             else ("kernel_min", sum_key))
        for name in positivity_fields:
            value = float(raw[name])
            if is_signed_kernel(config.model):
                # Signed kernels and negative nonzero sums are permitted. Exact
                # zeros are detected in invalid_normalizer_count, not extrema.
                continue
            if name == "kernel_min" and "negative_weight_beyond_rounding_count" in raw:
                # The row-power shifted evaluation (attention/shifted_polynomial.py) resolves a weight to its
                # terms' FP32 rounding in row units, so a key far below its row's largest power may round below
                # zero; only a negative beyond that resolution is invalid.
                beyond = int(float(raw["negative_weight_beyond_rounding_count"]))
                if beyond:
                    issues.append(f"layer {index}: {beyond} negative kernel values beyond rounding, "
                                  f"kernel_min={value}")
                continue
            # Stable exact softmax may underflow individual weights to zero, and a sum of
            # squares may be exactly zero at a common root; neither may be negative.
            invalid = (value < 0 if (not config.model.attention_normalization or name == "kernel_min" and (
                                         config.model.attention_degree is None
                                         or has_sum_of_squares_kernel(config.model)))
                       else value <= 0)
            if math.isfinite(value) and invalid:
                issues.append(f"layer {index}: invalid {name}={value}")
        layers.append(layer)
    if len(layers) != config.model.num_layers:
        issues.append(f"Expected {config.model.num_layers} layers, got {len(layers)}")
    coefficient_report = None
    normalization_report = None
    spline = getattr(config.model, "attention_kernel_basis", "polynomial") == "bspline"
    if config.model.quadratic_mode != "fixed":
        coefficient_report = quadratic_coefficient_report(params, config)
        if not coefficient_report["finite"]:
            issues.append("Nonfinite quadratic coefficients")
    elif spline:
        coefficient_report = spline_coefficient_report(params, raw_layers, config)
        if not coefficient_report["finite"]:
            issues.append("Nonfinite B-spline coefficients or projection parameters")
    elif config.model.attention_coefficient_conditioning in ("query", "query_key"):
        from scaffolds.transformer.attention.parameters import coefficient_coordinates
        compact_orders = (coefficient_coordinates(config.model)
                          if config.model.attention_coefficient_parameterization == "direct" else None)
        coefficient_report = query_coefficient_report(
            params, raw_layers, amplitude_scale=config.model.attention_coefficient_amplitude_scale,
            coefficient_scale=config.model.attention_coefficient_scale,
            readout_scale=config.model.attention_coefficient_readout_scale,
            activation=config.model.attention_coefficient_activation,
            orders=compact_orders,
            parameterization=config.model.attention_coefficient_parameterization,
            input_power=getattr(config.model, "attention_coefficient_input_power", 0),
            zero_constant=getattr(config.model, "attention_coefficient_zero_constant", False))
        if not coefficient_report["finite"]:
            issues.append("Nonfinite query-dependent polynomial coefficients or projection parameters")
        if getattr(config.model, "attention_coefficient_input_normalization", "none") == "l2":
            coefficient_report["generator_input"] = coefficient_input_report(raw_layers, config.model)
            if not coefficient_report["generator_input"]["finite"]:
                issues.append("Nonfinite coefficient-generator inputs or projections")
        if getattr(config.model, "attention_forget_gate", False):
            coefficient_report["forget_gate"] = forget_gate_report(
                params, raw_layers, form=getattr(config.model, "attention_forget_gate_form", "input"),
                conditioning=getattr(config.model, "attention_forget_gate_conditioning", "query"),
                rate_activation=getattr(config.model, "attention_forget_gate_rate_activation", "softplus"),
                constant_rate=getattr(config.model, "attention_forget_gate_constant_rate", "learned"),
                mode=getattr(config.model, "attention_forget_gate_mode", "cumulative"))
            if not coefficient_report["forget_gate"]["finite"]:
                issues.append("Nonfinite forget gate parameters or decay")
        if getattr(config.model, "attention_coefficient_gate", "none") != "none":
            coefficient_report["coefficient_gates"] = coefficient_gate_report(
                params, raw_layers, gate=config.model.attention_coefficient_gate)
            if not coefficient_report["coefficient_gates"]["finite"]:
                issues.append("Nonfinite coefficient gate parameters or gates")
        if getattr(config.model, "attention_score_bias", "none") != "none":
            coefficient_report["score_biases"] = score_bias_report(params, raw_layers, config)
            if not coefficient_report["score_biases"]["finite"]:
                issues.append("Nonfinite score-bias parameters")
        if getattr(config.model, "attention_score_transform", "identity") != "identity":
            coefficient_report["score_transform"] = score_transform_report(raw_layers, config)
    elif getattr(config.model, "attention_b1", "none") != "none":
        coefficient_report = b1_report(params, raw_layers, config.model)
        if config.model.attention_b1 in BEA_MODES and config.model.attention_b1.endswith("_geom"):
            normalization_report = band_normalization_report(params)
            if not normalization_report["finite"]:
                issues.append("Nonfinite geometric normalization parameters")
        if not coefficient_report["finite"]:
            issues.append("Nonfinite B1 projections, coefficients or per-head measurements")
    elif has_score_mlp(config.model):
        coefficient_report = score_mlp_report(params, raw_layers, config.model)
        if not coefficient_report["finite"]:
            issues.append("Nonfinite score-MLP parameters or unit values")
        if getattr(config.model, "attention_forget_gate", False):
            coefficient_report["forget_gate"] = forget_gate_report(params, raw_layers)
            if not coefficient_report["forget_gate"]["finite"]:
                issues.append("Nonfinite forget gate parameters or decay")
    elif has_learned_polynomial(config.model):
        coefficient_report = polynomial_coefficient_report(params, config)
        if not coefficient_report["finite"]:
            issues.append("Nonfinite polynomial coefficients")
        if getattr(config.model, "attention_forget_gate", False):
            # Static coefficients take the input-free gate, the per-order query-key gate (rates and half-lives
            # per layer, head and order), or the shared cumulative input gate.
            gate_conditioning = getattr(config.model, "attention_forget_gate_conditioning", "query")
            coefficient_report["forget_gate"] = (
                forget_gate_report(params, raw_layers, conditioning="none") if gate_conditioning == "none" else
                forget_gate_report(params, raw_layers, conditioning=gate_conditioning,
                                   mode=getattr(config.model, "attention_forget_gate_mode", "cumulative")))
            if not coefficient_report["forget_gate"]["finite"]:
                issues.append("Nonfinite forget gate parameters or decay")
    elif has_fixed_polynomial(config.model):
        values = np.asarray(config.model.attention_fixed_coefficients, dtype=np.float32)
        coefficient_report = {
            "effective_coefficient_names": [COEFFICIENT_NAMES[order] if order < len(COEFFICIENT_NAMES)
                                             else f"degree_{order}" for order in range(len(values))],
            "effective": _serializable(values),
            "finite": bool(np.all(np.isfinite(values))),
            "trainable": False,
        }
        if not coefficient_report["finite"]:
            issues.append("Nonfinite fixed polynomial coefficients")
        if getattr(config.model, "attention_score_transform", "identity") != "identity":
            coefficient_report["score_transform"] = score_transform_report(raw_layers, config)
    elif has_fixed_square_factors(config.model):
        from scaffolds.transformer.attention.nonnegative_polynomial import effective_coefficients_numpy, factor_names

        factors = np.asarray(config.model.attention_fixed_square_factors, dtype=np.float32)
        effective = effective_coefficients_numpy(factors, config.model.attention_degree)
        coefficient_report = {
            "raw_parameter_names": factor_names(config.model.attention_degree),
            "raw": _serializable(factors),
            "effective_coefficient_names": [COEFFICIENT_NAMES[order] if order < len(COEFFICIENT_NAMES)
                                            else f"degree_{order}" for order in range(len(effective))],
            "effective": _serializable(effective),
            "finite": bool(np.all(np.isfinite(factors)) and np.all(np.isfinite(effective))),
            "trainable": False,
        }
        if not coefficient_report["finite"]:
            issues.append("Nonfinite fixed square factors")
    if getattr(config.model, "attention_forget_gate", False) and coefficient_report is None:
        # Softmax and the exponential have no coefficients; their forget gate is reported alone (a
        # query-key gate over every causal pair, with its key projection).
        coefficient_report = {"forget_gate": forget_gate_report(
            params, raw_layers, form=getattr(config.model, "attention_forget_gate_form", "input"),
            conditioning=getattr(config.model, "attention_forget_gate_conditioning", "query"),
            rate_activation=getattr(config.model, "attention_forget_gate_rate_activation", "softplus"),
            constant_rate=getattr(config.model, "attention_forget_gate_constant_rate", "learned"),
            mode=getattr(config.model, "attention_forget_gate_mode", "cumulative"))}
        if not coefficient_report["forget_gate"]["finite"]:
            issues.append("Nonfinite forget gate parameters or decay")
    scale_report = None
    gain_report = None
    head_scale_report = None
    token_scale_report = None
    if config.model.qk_norm:
        if config.model.qk_norm_type in ("rms_norm", "rms_norm_cosine"):
            gain_report = qk_norm_gain_report(params)
            if not gain_report["finite"]:
                issues.append("Nonfinite QK RMSNorm gains")
            if config.model.qk_norm_head_scale:
                head_scale_report = qk_norm_head_scale_report(params)
                if not head_scale_report["finite"]:
                    issues.append("Nonfinite QK RMSNorm head scales")
            if getattr(config.model, "qk_norm_token_scale", "none") != "none":
                token_scale_report = qk_norm_token_scale_report(params, raw_layers)
                if not token_scale_report["finite"]:
                    issues.append("Nonfinite per-token QK scale gate")
        else:
            scale_report = qk_norm_scale_report(params, config)
            if not scale_report["finite"]:
                issues.append("Nonfinite QK-norm scales")
    report = {
        "format": "shared-transformer-attention-diagnostics",
        "version": 1,
        "step": int(state.step),
        **attention_identity(config),
        "sample": provenance,
        "kernel_values": ("vector_gated_recurrence" if config.model.attention_mechanism == "gla" else
                          ("polynomial_gated_delta_rule_recurrence" if config.model.gdn_polynomial_degree > 1
                           else "gated_delta_rule_recurrence") if config.model.attention_mechanism == "gated_deltanet" else
                          (("row_max_shifted_exp" if getattr(config.model, "attention_exp_shift", "none") == "row_max"
                            else "unshifted_exp") if config.model.attention_degree is None else
                           "unshifted_learned_polynomial" if has_learned_polynomial(config.model) else "unshifted_taylor")
                          if not config.model.attention_normalization else
                          "unshifted_learned_quadratic" if config.model.quadratic_mode != "fixed" else
                          "unshifted_learned_polynomial" if has_learned_polynomial(config.model) else
                          "row_max_shifted_exp" if config.model.attention_degree is None else "unshifted_taylor"),
        "layers": layers,
        "valid": not issues,
        "issues": issues,
    }
    if coefficient_report is not None:
        report["coefficients"] = coefficient_report
    if has_fixed_polynomial(config.model):
        transform = getattr(config.model, "attention_score_transform", "identity")
        report["kernel_values"] = ("unshifted_fixed_polynomial" if transform == "identity"
                                   else f"unshifted_{transform}")
    elif has_fixed_square_factors(config.model):
        report["kernel_values"] = "unshifted_fixed_sum_of_squares"
    if config.model.attention_coefficient_conditioning in ("query", "query_key"):
        # "shifted" names row-max shifting; the score biases have their own label.
        transform = getattr(config.model, "attention_score_transform", "identity")
        report["kernel_values"] = ("query_polynomial_with_per_degree_score_biases"
                                   if getattr(config.model, "attention_score_bias", "none") != "none"
                                   else f"query_polynomial_of_{transform}_scores" if transform != "identity"
                                   else "unshifted_query_polynomial")
    if getattr(config.model, "attention_polynomial_shift", "none") != "none":
        # In units of each row's largest power (attention/shifted_polynomial.py), for every coefficient source.
        report["kernel_values"] = "row_power_shifted_" + report["kernel_values"].removeprefix("unshifted_")
    if spline:
        report["kernel_values"] = ("unshifted_query_spline" if config.model.attention_coefficient_conditioning == "query"
                                   else "unshifted_spline")
        report["spline_score_coverage"] = spline_coverage_report(raw_layers, config)
    if getattr(config.model, "attention_b1", "none") in ("degree8", "full"):
        report["kernel_values"] = "b1_signed_weights"
    if getattr(config.model, "attention_b1", "none") in BEA_MODES:
        report["kernel_values"] = "bea_signed_weights"
    if normalization_report is not None:
        report["band_normalization"] = normalization_report
    if has_score_mlp(config.model):
        report["kernel_values"] = ("unshifted_score_mlp" if config.model.attention_score_mlp_form == "kernel"
                                   else "unshifted_exp_times_one_plus_score_mlp")
    from scaffolds.transformer.configs.base import _exponential_kernel

    transform = getattr(config.model, "attention_score_transform", "identity")
    if transform != "identity" and report["kernel_values"] == "unshifted_learned_polynomial":
        # A learned static polynomial of transformed scores, named as the query polynomial's.
        report["kernel_values"] = f"learned_polynomial_of_{transform}_scores"
    prefactor = getattr(config.model, "attention_score_prefactor", "none")
    if prefactor != "none" and not _exponential_kernel(config.model):
        # W = f(s) p(z): the polynomial's label times its prefactor of the raw score (the exponential's score
        # functions are in its attention formula).
        report["kernel_values"] += f"_times_{prefactor}_of_raw_scores"
    if scale_report is not None:
        report["qk_norm_scale"] = scale_report
    if gain_report is not None:
        report["qk_norm_gains"] = gain_report
    if head_scale_report is not None:
        report["qk_norm_head_scales"] = head_scale_report
    if token_scale_report is not None:
        report["qk_norm_token_scales"] = token_scale_report
    return report
