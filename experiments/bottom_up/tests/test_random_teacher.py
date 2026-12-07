from flax import nnx
import jax
import numpy as np
import pytest

from experiments.bottom_up.random_teacher import forward, relative_entropy
from scaffolds.transformer.data.corpora.random_teacher_v1.build import decoder, teacher

NARROW_ARCH = dict(
    num_layers=2, degree=4, hidden_size=32, num_heads=1,
    qk_head_dim=4, value_head_dim=32, intermediate_size=96, vocab_size=64,
)


def test_kl_direction_and_full_vocabulary():
    p, q = np.array([.125, .25, .625]), np.array([.5, .3, .2])
    assert np.isclose(relative_entropy(np.log(p), np.log(q)), np.sum(p * np.log(p / q)))
    assert np.isclose(relative_entropy(np.log(p), np.log(p)), 0)
    assert not np.isclose(relative_entropy(np.log(q), np.log(p)), np.sum(p * np.log(p / q)))


def test_cold_teacher_draws_and_evaluation_match_full_temperature_distribution():
    graph, params, _ = teacher("exp", 11, **NARROW_ARCH)
    uniforms = np.random.default_rng(102).random((64, 4), dtype=np.float32)
    tokens, _ = decoder(graph, "exp", 0.05)(params, np.arange(4, dtype=np.int32), uniforms)
    logits = np.asarray(nnx.merge(graph, params)(tokens[:, :-1], deterministic=True), dtype=np.float64)
    scaled = logits / 0.05
    expected = scaled - np.logaddexp.reduce(scaled, axis=-1, keepdims=True)
    np.testing.assert_allclose(forward(graph, 0.05)(params, tokens[:, :-1]), expected, atol=2e-5, rtol=0)
    draws = (uniforms.T[:, :, None] >= np.exp(expected).cumsum(axis=-1)).sum(axis=-1).clip(max=63)
    np.testing.assert_array_equal(tokens[:, 1:], draws)


@pytest.mark.parametrize("fixed_coefficients", ([0.0, 1.0, 0.0, 0.0, 0.0], [1.0, 1.0, -1.0, 0.0, 0.0]))
def test_narrow_fixed_polynomial_teacher_parity_and_shared_backbone(fixed_coefficients):
    uniforms = np.random.default_rng(4242).random((64, 3), dtype=np.float32)
    start = np.array([0, 17, 63], dtype=np.int32)
    exp_g, exp_p, exp_id = teacher("exp", 11, **NARROW_ARCH)
    poly_g, poly_p, poly_id = teacher("poly", 11, **NARROW_ARCH, fixed_coefficients=fixed_coefficients)
    assert exp_id["backbone_sha256"] == poly_id["backbone_sha256"]
    assert exp_id["architecture"] == NARROW_ARCH and poly_id["architecture"] == NARROW_ARCH
    assert "fixed_coefficients" not in exp_id
    assert poly_id["fixed_coefficients"] == list(fixed_coefficients)
    coeff = np.asarray(poly_id["coefficients"])
    assert coeff.shape == (2, 1, 5)
    np.testing.assert_allclose(coeff[0, 0], fixed_coefficients)
    np.testing.assert_allclose(coeff[1, 0], fixed_coefficients)
    for fam, g, p in (("exp", exp_g, exp_p), ("poly", poly_g, poly_p)):
        seq, step_logits = decoder(g, fam, 0.05)(p, start, uniforms)
        assert seq.min() >= 0 and seq.max() < 64
        full = np.asarray(jax.jit(lambda params, x: nnx.merge(g, params)(x))(p, seq[:, :-1]))
        np.testing.assert_allclose(step_logits, full, atol=2e-4, rtol=0)
