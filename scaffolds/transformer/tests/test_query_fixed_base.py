"""Compare the full fixed-base weights and every gradient with independent dense formulas."""
import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.transformer.attention.input_dependent import query_polynomial_attention
from scaffolds.transformer.tests.test_mosaic_query import _assert_all, _inputs, _numpy_fp64, _vjp


def dense(q, k, v, c, base):
    s = jnp.einsum("bthd,bihd->bhti", q, k, preferred_element_type=jnp.float32) / math.sqrt(q.shape[-1])
    weights = (jnp.exp(s) if base in ("exp", "exp_product") else
               sum(s**r / math.factorial(r) for r in range(c.shape[-1])))
    for r in range(c.shape[-1]):
        weights = weights + c[..., r].transpose(0, 2, 1)[..., None] * s**r * (jnp.exp(s) if base == "exp_product" else 1.)
    weights = jnp.tril(weights)
    return jnp.einsum("bhti,bihd->bthd", weights, v, preferred_element_type=jnp.float32).astype(v.dtype)


@pytest.mark.parametrize("base", ("taylor", "exp", "exp_product"))
def test_reference_starts_at_base_and_trains_residual(base):
    operands, cotangent = _inputs(8, 64, time=8, heads=1)
    q, k, v, c = [x.astype(jnp.float32) for x in operands]
    c = jnp.zeros_like(c)
    actual = partial(query_polynomial_attention, query_fixed_base=base, backend="blocked")
    expected = partial(dense, base=base)
    a, ga = _vjp(actual, (q, k, v, c), cotangent.astype(jnp.float32))
    b, gb = _vjp(expected, (q, k, v, c), cotangent.astype(jnp.float32))
    for x, y in zip((a, *ga), (b, *gb), strict=True):
        np.testing.assert_allclose(x, y, rtol=2e-4, atol=2e-4)
    assert np.max(np.abs(ga[-1][..., 1:])) > 0


@pytest.mark.gpu
@pytest.mark.parametrize("base", ("taylor", "exp", "exp_product"))
def test_mosaic_residual_forward_and_vjp(base):
    if jax.default_backend() != "gpu":
        pytest.skip("requires a Mosaic GPU")
    operands, cotangent = _inputs(8, 64, time=512)
    q, k, v, c = operands
    signed = -0.35 * c
    operands = (q, k, v, signed)
    actual = partial(query_polynomial_attention, query_fixed_base=base, backend="mosaic")
    got = jax.jit(partial(_vjp, actual))(operands, cotangent)
    want = _numpy_fp64(operands, cotangent, fixed_base=base)
    _assert_all(got, want, base)


@pytest.mark.parametrize("base, fixed", [("exp", True), ("exp_product", False), ("taylor", False)])
def test_score_bins_reproduce_native_bias_and_amplitude_gradients(base, fixed):
    from scaffolds.transformer.configs import Config, ModelConfig
    from scaffolds.transformer.training.loop import accumulated_train_step
    from scaffolds.transformer.training.query_residual_probe import make_residual_probe
    from scaffolds.transformer.training.state import create_state

    config = Config()
    config.model = ModelConfig(vocab_size=32, max_seq_len=8, num_layers=2, hidden_size=16, num_heads=2,
        num_kv_heads=2, qk_head_dim=4, value_head_dim=8, intermediate_size=32, attention_degree=8,
        attention_normalization=False, attention_coefficients="learned", attention_coefficient_sharing="per_head",
        attention_coefficient_conditioning="query", attention_coefficient_activation="tanh",
        attention_coefficient_scale="factorial", attention_coefficient_amplitude_scale="factorial",
        attention_coefficient_amplitude_initial=0., attention_coefficient_projection_initial_std=.25,
        attention_query_fixed_base=base, attention_coefficient_initialization="zero",
        attention_coefficient_zero_constant=fixed, attention_backend="blocked",
        attention_output_scaling="head_rms_norm", initialization="transformer_reference")
    config.train.dtype = "float32"
    config.optim.warmup_steps = 0
    config.data.synthetic_vocab_size = 32
    config.data.sequence_length = 9
    rng = jax.random.key(42)
    state = create_state(config, rng)
    tokens = jax.random.randint(rng, (1, 2, 9), 0, 32)
    updated, _, coords = accumulated_train_step(state, tokens, jax.random.split(rng, 1),
                                                query_gradient_dynamics=True)
    fields = make_residual_probe(state.graphdef, config.model)(state.params, updated.params, tokens)
    assert fields["reconstruction_relative_error"] < .002
    for name, idx in (("bias", 0), ("amplitude", 2)):
        grad = fields[name + "_signed"].sum(axis=-1)
        np.testing.assert_allclose(grad, coords[idx], rtol=.003, atol=2.e-6)
        assert np.all(np.abs(fields[name + "_signed"]) <= fields[name + "_abs"] + 1.e-10)
    assert fields["pair_count"].sum() == 2*2*2*36
    assert np.count_nonzero(fields["coefficients"]) == 0
    assert np.any(fields["weight_delta_abs"])
    if fixed:
        assert not np.any(fields["updated_coefficients"][..., 0])
