"""CPU FP64 oracle and GPU Mosaic/fused qualification for static positive bases,
fixed log-hinge, unit-Hermite SoS, and non-unit initial QK head scale."""

from __future__ import annotations

from dataclasses import replace
import math
from types import SimpleNamespace

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.transformer.attention.core import attention_core
from scaffolds.transformer.attention.log_hinge import KERNEL_NAMES, log_hinge_attention
from scaffolds.transformer.attention.nonnegative_polynomial import (
    HERMITE_UNIT_SIGMA,
    effective_coefficients_numpy as sos_effective_numpy,
    hermite_factor_matrices,
    hermite_unit_initial_factors,
    static_square_coefficients,
    static_square_factors,
)
from scaffolds.transformer.attention.static_positive_bases import (
    BERNSTEIN_MIXTURE,
    POSITIVE_TAYLOR_MIXTURE,
    bernstein_to_monomial_matrix,
    effective_coefficients,
    effective_coefficients_numpy,
    initial_logits,
)
from scaffolds.transformer.attention.parameters import attention_parameter_specs
from scaffolds.transformer.configs import Config, ModelConfig, validate_config
from scaffolds.transformer.models import build_model, model_parameter_count
from scaffolds.transformer.training.diagnostics import attention_diagnostics, attention_identity
from scaffolds.transformer.training.optim import attention_weight_decay_mask


def _base_model(**changes) -> ModelConfig:
    defaults = dict(
        vocab_size=64,
        max_seq_len=16,
        num_layers=2,
        hidden_size=32,
        num_heads=2,
        num_kv_heads=2,
        qk_head_dim=8,
        value_head_dim=8,
        intermediate_size=64,
        attention_backend="blocked",
        attention_blocked_implementation="strips",
        attention_degree=None,
        attention_normalization=False,
        attention_output_scaling="head_rms_norm",
        attention_head_rms_prescale="max_abs",
        qk_norm=True,
        qk_norm_type="rms_norm",
        qk_norm_sharing="per_layer",
        qk_norm_initial_scale=None,
        qk_norm_head_scale=True,
        qk_norm_head_scale_initial=1.0,
        initialization="transformer_truncated_reference",
    )
    defaults.update(changes)
    return ModelConfig(**defaults)


def _train_config(model: ModelConfig) -> Config:
    base = Config()
    cfg = replace(
        base,
        data=replace(base.data, sequence_length=model.max_seq_len + 1, synthetic_vocab_size=model.vocab_size),
        model=model,
    )
    validate_config(cfg)
    return cfg


def _build(model_cfg: ModelConfig, seed: int = 0):
    rng = jax.random.PRNGKey(seed)
    return build_model(model_cfg, nnx.Rngs(params=rng, dropout=jax.random.fold_in(rng, 0)))


def _diag_state(model):
    graphdef, params = nnx.split(model, nnx.Param)
    return SimpleNamespace(graphdef=graphdef, params=params, step=0)


def _gpu_capability() -> str | None:
    if jax.default_backend() != "gpu":
        return None
    return getattr(jax.devices()[0], "compute_capability", None)


def test_qk_norm_head_scale_initial_doubles_scores_and_validates():
    cfg_unit = _train_config(_base_model(attention_exp_shift="row_max", qk_norm_head_scale_initial=1.0))
    cfg_two = _train_config(_base_model(attention_exp_shift="row_max", qk_norm_head_scale_initial=2.0))
    m1 = _build(cfg_unit.model, 0)
    m2 = _build(cfg_two.model, 0)
    s1 = nnx.state(m1, nnx.Param)
    s2 = nnx.state(m2, nnx.Param)
    np.testing.assert_allclose(np.asarray(s1["qk_norm_head_log_scale"][...]), 0.0, atol=1e-7)
    np.testing.assert_allclose(np.asarray(s2["qk_norm_head_log_scale"][...]), math.log(2.0), atol=1e-6)
    ident = attention_identity(cfg_two)
    assert ident["qk_norm_head_scale_initial"] == pytest.approx(2.0)
    assert "initially log(2)" in ident["attention_score_formula"]
    assert attention_identity(cfg_unit)["qk_norm_head_scale_initial"] == pytest.approx(1.0)
    assert "initially zero" in attention_identity(cfg_unit)["attention_score_formula"]

    with pytest.raises(ValueError):
        validate_config(_train_config(_base_model(qk_norm_head_scale=False, qk_norm_head_scale_initial=2.0)))
    with pytest.raises(ValueError):
        validate_config(_train_config(_base_model(qk_norm_head_scale_initial=0.0)))


def test_fixed_log_hinge_has_zero_kernel_params_and_matches_e2s():
    cfg = _train_config(
        _base_model(
            attention_log_hinge="fixed",
            attention_log_hinge_beta_neg_initial=1.0,
            attention_log_hinge_beta_pos_initial=2.0,
            attention_log_hinge_tau_initial=0.0,
        )
    )
    model = _build(cfg.model, 3)
    params = nnx.state(model, nnx.Param)
    assert not any("log_hinge" in str(path) for path, _ in jax.tree_util.tree_leaves_with_path(params))
    ident = attention_identity(cfg)
    assert ident["attention_kernel"] == KERNEL_NAMES["fixed"]
    assert ident["attention_log_hinge_parameter_count"] == 0
    assert model_parameter_count(cfg.model) == sum(
        leaf.size for leaf in jax.tree_util.tree_leaves(params)
    )

    tokens = jnp.arange(16, dtype=jnp.int32).reshape(2, 8)
    logits = model(tokens)
    assert logits.shape == (2, 8, 64)
    assert bool(jnp.all(jnp.isfinite(logits)))
    sample = jnp.arange(17, dtype=jnp.int32)[None, :]
    diag = attention_diagnostics(_diag_state(model), cfg, sample, {"sample": "test"})
    assert diag["valid"]
    assert diag["coefficients"]["mode"] == "fixed"
    assert diag["coefficients"]["finite"]
    np.testing.assert_allclose(diag["coefficients"]["beta_neg_bias"], 1.0)
    np.testing.assert_allclose(diag["coefficients"]["beta_pos_bias"], 2.0)
    np.testing.assert_allclose(diag["coefficients"]["tau"], 0.0)


def test_positive_taylor_mixture_fp64_oracle_and_model():
    degree = 8
    rng = np.random.default_rng(17)
    batch, time, heads, width = 2, 10, 2, 8
    q = jnp.asarray(rng.normal(scale=0.6, size=(batch, time, heads, width)), jnp.float32)
    k = jnp.asarray(rng.normal(scale=0.6, size=(batch, time, heads, width)), jnp.float32)
    v = jnp.asarray(rng.normal(scale=0.6, size=(batch, time, heads, width)), jnp.float32)
    alpha = jnp.asarray(rng.normal(scale=0.5, size=(heads, degree + 1)), jnp.float32)
    cotangent = jnp.asarray(rng.normal(size=(batch, time, heads, width)), jnp.float32)

    # Zero-logit initialization reproduces exact T_m(z) / (m+1)
    init_a = jnp.asarray(initial_logits(degree, POSITIVE_TAYLOR_MIXTURE), jnp.float32)
    init_c = np.asarray(effective_coefficients(init_a, degree, parameterization=POSITIVE_TAYLOR_MIXTURE), np.float64)
    expected_init = np.array([1.0 / ((degree + 1) * math.factorial(r)) for r in range(degree + 1)])
    np.testing.assert_allclose(init_c, expected_init, rtol=1e-6, atol=1e-12)

    def forward(q_, k_, v_, a_):
        coeffs = effective_coefficients(a_, degree, parameterization=POSITIVE_TAYLOR_MIXTURE)
        qcoeffs = jnp.broadcast_to(coeffs[None, None], (batch, time, heads, degree + 1))
        return attention_core(
            q_, k_, v_,
            backend="blocked",
            attention_degree=degree,
            attention_normalization=False,
            query_polynomial_coefficients=qcoeffs,
            attention_coefficient_activation="tanh",
            score_transform="softplus",
            score_prefactor="exp",
            blocked_implementation="strips",
        )

    out, vjp = jax.vjp(forward, q, k, v, alpha)
    dq, dk, dv, da = vjp(cotangent)

    # Independent FP64 oracle
    qf, kf, vf, af, dof = (np.asarray(x, np.float64) for x in (q, k, v, alpha, cotangent))
    shifted = af - af.max(axis=-1, keepdims=True)
    theta = np.exp(shifted)
    theta /= theta.sum(axis=-1, keepdims=True)
    inv_f = np.array([1.0 / math.factorial(r) for r in range(degree + 1)], dtype=np.float64)
    c_ref = theta * inv_f
    scores = np.einsum("bthd,bshd->bhts", qf, kf) / math.sqrt(width)
    z = np.logaddexp(0.0, scores)
    sig = 1.0 / (1.0 + np.exp(-scores))
    pref = np.exp(scores)
    poly = sum(c_ref[None, :, None, None, r] * (z ** r) for r in range(degree + 1))
    dpoly = sum(r * c_ref[None, :, None, None, r] * (z ** (r - 1)) for r in range(1, degree + 1))
    causal = np.tril(np.ones((time, time), bool))[None, None]
    w = np.where(causal, pref * poly, 0.0)
    out_ref = np.einsum("bhts,bshd->bthd", w, vf)
    dp = np.where(causal, np.einsum("bthd,bshd->bhts", dof, vf), 0.0)
    ds = dp * pref * (poly + dpoly * sig)
    dq_ref = np.einsum("bhts,bshd->bthd", ds, kf) / math.sqrt(width)
    dk_ref = np.einsum("bhts,bthd->bshd", ds, qf) / math.sqrt(width)
    dv_ref = np.einsum("bhts,bthd->bshd", w, dof)
    dc_ref = np.stack([np.sum(dp * pref * (z ** r), axis=(0, 2, 3)) for r in range(degree + 1)], axis=-1)
    dtheta_ref = dc_ref * inv_f
    da_ref = theta * (dtheta_ref - np.sum(theta * dtheta_ref, axis=-1, keepdims=True))

    np.testing.assert_allclose(np.asarray(out), out_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(dq), dq_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(dk), dk_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(dv), dv_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(da), da_ref, rtol=1e-5, atol=1e-5)

    # End-to-end model, decay mask, and diagnostics
    cfg = _train_config(
        _base_model(
            attention_degree=degree,
            attention_coefficients="learned",
            attention_coefficient_sharing="per_head",
            attention_coefficient_parameterization=POSITIVE_TAYLOR_MIXTURE,
            attention_score_transform="softplus",
            attention_score_prefactor="exp",
        )
    )
    model = _build(cfg.model, 5)
    params = nnx.state(model, nnx.Param)
    excluded = frozenset(spec.name for spec in attention_parameter_specs(cfg.model) if not spec.weight_decay)
    mask = attention_weight_decay_mask(params, excluded_names=excluded)
    assert not bool(mask["polynomial_coefficients"].get_value())
    sample = jnp.arange(17, dtype=jnp.int32)[None, :]
    diag = attention_diagnostics(_diag_state(model), cfg, sample, {"sample": "test"})
    assert diag["valid"]
    assert "simplex_weights" in diag["coefficients"]
    np.testing.assert_allclose(np.sum(diag["coefficients"]["simplex_weights"], axis=-1), 1.0, atol=1e-6)


def test_bernstein_mixture_fp64_oracle_and_model():
    degree = 8
    rng = np.random.default_rng(29)
    batch, time, heads, width = 2, 10, 2, 8
    q_raw = rng.normal(size=(batch, time, heads, width))
    k_raw = rng.normal(size=(batch, time, heads, width))
    # Unit-cosine operands scaled by sqrt(width) so q.k / sqrt(width) = cos(q, k) in [-1, 1]
    q = jnp.asarray((q_raw / np.linalg.norm(q_raw, axis=-1, keepdims=True)) * math.sqrt(width), jnp.float32)
    k = jnp.asarray(k_raw / np.linalg.norm(k_raw, axis=-1, keepdims=True), jnp.float32)
    v = jnp.asarray(rng.normal(scale=0.6, size=(batch, time, heads, width)), jnp.float32)
    alpha = jnp.asarray(rng.normal(scale=0.7, size=(heads, degree + 1)), jnp.float32)
    cotangent = jnp.asarray(rng.normal(size=(batch, time, heads, width)), jnp.float32)

    # Verify init matches exp(c) within 5% across [-1, 1]
    w0, c0 = effective_coefficients_numpy(initial_logits(degree, BERNSTEIN_MIXTURE), degree, parameterization=BERNSTEIN_MIXTURE)
    grid = np.linspace(-1.0, 1.0, 201)
    vals = sum(c0[r] * (grid ** r) for r in range(degree + 1))
    assert np.all(vals > 0.0)
    ratio = vals / np.exp(grid)
    assert np.max(np.abs(ratio / np.mean(ratio) - 1.0)) < 0.05

    def forward(q_, k_, v_, a_):
        coeffs = effective_coefficients(a_, degree, parameterization=BERNSTEIN_MIXTURE)
        return attention_core(
            q_, k_, v_,
            backend="blocked",
            attention_degree=degree,
            attention_normalization=False,
            polynomial_coefficients=coeffs,
            blocked_implementation="strips",
        )

    out, vjp = jax.vjp(forward, q, k, v, alpha)
    dq, dk, dv, da = vjp(cotangent)

    # Direct Bernstein FP64 oracle (without monomial conversion)
    qf, kf, vf, af, dof = (np.asarray(x, np.float64) for x in (q, k, v, alpha, cotangent))
    shifted = af - af.max(axis=-1, keepdims=True)
    theta = np.exp(shifted)
    theta /= theta.sum(axis=-1, keepdims=True)
    scores = np.einsum("bthd,bshd->bhts", qf, kf) / math.sqrt(width)
    u = 0.5 * (1.0 + scores)
    basis = np.stack(
        [math.comb(degree, r) * (u ** r) * ((1.0 - u) ** (degree - r)) for r in range(degree + 1)],
        axis=-1,
    )
    dbasis_du = np.stack(
        [
            math.comb(degree, r) * (
                (r * (u ** (r - 1)) * ((1.0 - u) ** (degree - r)) if r > 0 else 0.0)
                - ((degree - r) * (u ** r) * ((1.0 - u) ** (degree - r - 1)) if r < degree else 0.0)
            )
            for r in range(degree + 1)
        ],
        axis=-1,
    )
    causal = np.tril(np.ones((time, time), bool))[None, None]
    w = np.where(causal, np.einsum("hr,bhtsr->bhts", theta, basis), 0.0)
    dw_ds = 0.5 * np.einsum("hr,bhtsr->bhts", theta, dbasis_du)
    out_ref = np.einsum("bhts,bshd->bthd", w, vf)
    dp = np.where(causal, np.einsum("bthd,bshd->bhts", dof, vf), 0.0)
    ds = dp * dw_ds
    dq_ref = np.einsum("bhts,bshd->bthd", ds, kf) / math.sqrt(width)
    dk_ref = np.einsum("bhts,bthd->bshd", ds, qf) / math.sqrt(width)
    dv_ref = np.einsum("bhts,bthd->bshd", w, dof)
    dtheta_ref = np.einsum("bhts,bhtsr->hr", dp, basis)
    da_ref = theta * (dtheta_ref - np.sum(theta * dtheta_ref, axis=-1, keepdims=True))

    np.testing.assert_allclose(np.asarray(out), out_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(dq), dq_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(dk), dk_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(dv), dv_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(da), da_ref, rtol=1e-5, atol=1e-5)

    # Validation rejects non-cosine QK norm
    with pytest.raises(ValueError):
        _train_config(
            _base_model(
                attention_degree=degree,
                attention_coefficients="learned",
                attention_coefficient_sharing="per_head",
                attention_coefficient_parameterization=BERNSTEIN_MIXTURE,
                qk_norm_type="rms_norm",
            )
        )

    cfg = _train_config(
        _base_model(
            attention_degree=degree,
            attention_coefficients="learned",
            attention_coefficient_sharing="per_head",
            attention_coefficient_parameterization=BERNSTEIN_MIXTURE,
            qk_norm_type="rms_norm_cosine",
            qk_norm_head_scale=False,
        )
    )
    model = _build(cfg.model, 7)
    sample = jnp.arange(17, dtype=jnp.int32)[None, :]
    diag = attention_diagnostics(_diag_state(model), cfg, sample, {"sample": "test"})
    assert diag["valid"]
    assert "simplex_weights" in diag["coefficients"]
    np.testing.assert_allclose(np.sum(diag["coefficients"]["simplex_weights"], axis=-1), 1.0, atol=1e-6)


def test_hermite_unit_sos_m12_orthonormality_scale_invariance_and_oracle():
    degree = 12
    h1, h2 = hermite_factor_matrices(degree, HERMITE_UNIT_SIGMA)
    assert h1.shape == (7, 7) and h2.shape == (6, 6)
    init = np.asarray(hermite_unit_initial_factors(degree), dtype=np.float64)
    np.testing.assert_allclose(np.linalg.norm(init), 1.0, atol=1e-12)

    # Initial factors reproduce exact T_12(s) up to positive scalar
    factors_init = np.asarray(
        static_square_factors(jnp.asarray(init, jnp.float32), degree, parameterization="hermite_unit"),
        dtype=np.float64,
    )
    eff_init = sos_effective_numpy(factors_init, degree)
    taylor = np.array([1.0 / math.factorial(r) for r in range(degree + 1)], dtype=np.float64)
    np.testing.assert_allclose(eff_init / eff_init[0], taylor, rtol=1e-6, atol=1e-8)

    # Radial scale invariance: scaling stored theta leaves factors unchanged
    scaled = static_square_factors(jnp.asarray(3.7 * init, jnp.float32), degree, parameterization="hermite_unit")
    np.testing.assert_allclose(np.asarray(scaled), factors_init, rtol=1e-6, atol=1e-7)

    # FP64 gradient oracle for attention_core + hermite_unit
    rng = np.random.default_rng(41)
    batch, time, heads, width = 2, 8, 2, 8
    q = jnp.asarray(rng.normal(scale=0.5, size=(batch, time, heads, width)), jnp.float32)
    k = jnp.asarray(rng.normal(scale=0.5, size=(batch, time, heads, width)), jnp.float32)
    v = jnp.asarray(rng.normal(scale=0.5, size=(batch, time, heads, width)), jnp.float32)
    theta = jnp.asarray(np.broadcast_to(init, (heads, degree + 1)) + 0.1 * rng.normal(size=(heads, degree + 1)), jnp.float32)
    cotangent = jnp.asarray(rng.normal(size=(batch, time, heads, width)), jnp.float32)

    def forward(q_, k_, v_, th_):
        factors = static_square_factors(th_, degree, parameterization="hermite_unit")
        return attention_core(
            q_, k_, v_,
            backend="blocked",
            attention_degree=degree,
            attention_normalization=False,
            polynomial_square_factors=factors,
            blocked_implementation="strips",
        )

    out, vjp = jax.vjp(forward, q, k, v, theta)
    dq, dk, dv, dth = vjp(cotangent)
    # Radial component of gradient wrt theta is ~0 due to unit L2 normalization
    radial = np.sum(np.asarray(theta) * np.asarray(dth), axis=-1)
    np.testing.assert_allclose(radial, 0.0, atol=1e-5)

    # Compare against finite-difference / FP64 direct Hermite evaluation
    qf, kf, vf, thf, dof = (np.asarray(x, np.float64) for x in (q, k, v, theta, cotangent))
    unit_th = thf / np.sqrt(np.sum(thf ** 2, axis=-1, keepdims=True) + 1e-12)
    scores = np.einsum("bthd,bshd->bhts", qf, kf) / math.sqrt(width)
    # Evaluate He_j(s/sigma)/sqrt(j!) directly via recurrence
    x_s = scores / HERMITE_UNIT_SIGMA
    he = [np.ones_like(x_s), x_s]
    for n in range(1, degree // 2):
        he.append(x_s * he[-1] - n * he[-2])
    h_vals = np.stack([he[j] / math.sqrt(math.factorial(j)) for j in range(degree // 2 + 1)], axis=-1)
    q1_val = np.einsum("hj,bhtsj->bhts", unit_th[:, :7], h_vals)
    q2_val = np.einsum("hj,bhtsj->bhts", unit_th[:, 7:], h_vals[..., :6])
    causal = np.tril(np.ones((time, time), bool))[None, None]
    w_ref = np.where(causal, q1_val ** 2 + q2_val ** 2, 0.0)
    out_ref = np.einsum("bhts,bshd->bthd", w_ref, vf)
    np.testing.assert_allclose(np.asarray(out), out_ref, rtol=1e-4, atol=1e-4)

    # End-to-end model and diagnostics
    cfg = _train_config(
        _base_model(
            attention_degree=degree,
            attention_coefficients="learned",
            attention_coefficient_sharing="per_head",
            attention_coefficient_parameterization="sum_of_squares",
            attention_static_sos_parameterization="hermite_unit",
        )
    )
    model = _build(cfg.model, 11)
    sample = jnp.arange(17, dtype=jnp.int32)[None, :]
    diag = attention_diagnostics(_diag_state(model), cfg, sample, {"sample": "test"})
    assert diag["valid"]
    assert diag["coefficients"]["raw_parameter_names"][0] == "hermite_q1_0"


def _rel_l2(a, b) -> float:
    af, bf = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(af - bf) / max(np.linalg.norm(bf), 1e-12))


@pytest.mark.gpu
def test_gpu_qk_head_scale_initial_two():
    if _gpu_capability() is None:
        pytest.skip("GPU required")
    cfg_blocked = _train_config(
        _base_model(
            max_seq_len=128,
            qk_head_dim=64,
            value_head_dim=64,
            hidden_size=128,
            intermediate_size=256,
            attention_backend="blocked",
            attention_exp_shift="row_max",
            qk_norm_head_scale_initial=2.0,
        )
    )
    cfg_fused = replace(cfg_blocked, model=replace(cfg_blocked.model, attention_backend="fused"))
    m_b = _build(cfg_blocked.model, 9)
    m_f = _build(cfg_fused.model, 9)
    tokens = (jnp.arange(128, dtype=jnp.int32) % 64)[None, :]
    targets = jnp.roll(tokens, -1, axis=-1)

    def loss_fn(m):
        logits = m(tokens).astype(jnp.float32)
        return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits), targets[..., None], axis=-1))

    lb, gb = nnx.value_and_grad(loss_fn)(m_b)
    lf, gf = nnx.value_and_grad(loss_fn)(m_f)
    assert abs(float(lf) - float(lb)) < 1e-3
    assert _rel_l2(gf["qk_norm_head_log_scale"][...], gb["qk_norm_head_log_scale"][...]) < 1e-2


def _check_mosaic_case(case: str):
    rng = np.random.default_rng(100 + sum(ord(ch) for ch in case))
    batch, time, heads, width = 1, 256, 2, 64
    q_raw = rng.normal(scale=0.5, size=(batch, time, heads, width))
    k_raw = rng.normal(scale=0.5, size=(batch, time, heads, width))
    if case == "bernstein_m8":
        q_raw = (q_raw / np.linalg.norm(q_raw, axis=-1, keepdims=True)) * math.sqrt(width)
        k_raw = k_raw / np.linalg.norm(k_raw, axis=-1, keepdims=True)
    q = jnp.asarray(q_raw, jnp.bfloat16)
    k = jnp.asarray(k_raw, jnp.bfloat16)
    v = jnp.asarray(rng.normal(scale=0.5, size=(batch, time, heads, width)), jnp.bfloat16)
    cotangent = jnp.asarray(rng.normal(scale=0.5, size=(batch, time, heads, width)), jnp.bfloat16)

    if case == "positive_taylor_m8":
        degree = 8
        p = jnp.asarray(rng.normal(scale=0.3, size=(heads, degree + 1)), jnp.float32)

        def run(backend, q_, k_, v_, p_):
            c = effective_coefficients(p_, degree, parameterization=POSITIVE_TAYLOR_MIXTURE)
            qc = jnp.broadcast_to(c[None, None], (batch, time, heads, degree + 1))
            return attention_core(
                q_, k_, v_, backend=backend, attention_degree=degree, attention_normalization=False,
                query_polynomial_coefficients=qc, attention_coefficient_activation="tanh",
                score_transform="softplus", score_prefactor="exp", blocked_implementation="strips",
            )
    elif case == "bernstein_m8":
        degree = 8
        p = jnp.asarray(
            np.broadcast_to(initial_logits(degree, BERNSTEIN_MIXTURE), (heads, degree + 1))
            + 0.2 * rng.normal(size=(heads, degree + 1)),
            jnp.float32,
        )

        def run(backend, q_, k_, v_, p_):
            c = effective_coefficients(p_, degree, parameterization=BERNSTEIN_MIXTURE)
            return attention_core(
                q_, k_, v_, backend=backend, attention_degree=degree, attention_normalization=False,
                polynomial_coefficients=c, blocked_implementation="strips",
            )
    else:
        degree = 12
        init = np.asarray(hermite_unit_initial_factors(degree), dtype=np.float32)
        p = jnp.asarray(np.broadcast_to(init, (heads, degree + 1)) + 0.05 * rng.normal(size=(heads, degree + 1)), jnp.float32)

        def run(backend, q_, k_, v_, p_):
            f = static_square_factors(p_, degree, parameterization="hermite_unit")
            return attention_core(
                q_, k_, v_, backend=backend, attention_degree=degree, attention_normalization=False,
                polynomial_square_factors=f, blocked_implementation="strips",
            )

    out_ref, vjp_ref = jax.vjp(lambda q_, k_, v_, p_: run("blocked", q_, k_, v_, p_), q, k, v, p)
    grads_ref = vjp_ref(cotangent)
    out_mos, vjp_mos = jax.vjp(lambda q_, k_, v_, p_: run("mosaic", q_, k_, v_, p_), q, k, v, p)
    grads_mos = vjp_mos(cotangent)

    assert _rel_l2(out_mos, out_ref) < 2e-2
    for g_mos, g_ref in zip(grads_mos, grads_ref, strict=True):
        assert _rel_l2(g_mos, g_ref) < 3e-2


@pytest.mark.gpu
def test_gpu_mosaic_positive_taylor_m8():
    if _gpu_capability() not in ("9.0", "10.0"):
        pytest.skip("Mosaic transformed/prefactor kernels require H100 (9.0) or B200 (10.0)")
    _check_mosaic_case("positive_taylor_m8")


@pytest.mark.gpu
def test_gpu_mosaic_bernstein_m8():
    if _gpu_capability() not in ("9.0", "10.0", "10.3"):
        pytest.skip("Mosaic GPU backend requires H100, B200, or B300")
    _check_mosaic_case("bernstein_m8")


@pytest.mark.gpu
def test_gpu_mosaic_hermite_unit_m12():
    if _gpu_capability() not in ("9.0", "10.0", "10.3"):
        pytest.skip("Mosaic GPU backend requires H100, B200, or B300")
    _check_mosaic_case("hermite_unit_m12")
