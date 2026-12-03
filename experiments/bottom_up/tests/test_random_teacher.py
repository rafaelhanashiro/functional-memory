from flax import nnx
import jax
import numpy as np
import pytest

from experiments.bottom_up.random_teacher import relative_entropy
from scaffolds.transformer.data.corpora.random_teacher_v1.build import decoder, teacher


@pytest.mark.parametrize("layers, degree", [(3, 4), (2, 8)])
def test_common_backbone_and_cached_decoder(layers, degree):
    uniforms = np.random.default_rng(8139).random((64, 2), dtype=np.float32)
    backbone = []
    for family in ("poly", "exp"):
        graph, params, identity = teacher(family, 11, num_layers=layers, degree=degree)
        arch = {"num_layers": layers, "degree": degree}
        assert identity.get("architecture") == (None if (layers, degree) == (3, 4) else arch)
        backbone.append(identity["backbone_sha256"])
        sequence, step_logits = decoder(graph, family)(params, np.array([3, 17], np.int32), uniforms)
        full = np.asarray(jax.jit(lambda p, x: nnx.merge(graph, p)(x))(params, sequence[:, :-1]))
        np.testing.assert_allclose(step_logits, full, atol=2e-4, rtol=0)
        if family == "poly":
            coeff = np.asarray(identity["coefficients"])
            assert coeff.shape == (layers, 4, degree + 1) and coeff.min() < 0 < coeff.max()
            assert np.all(np.abs(coeff) <= 1) and len(np.unique(coeff.reshape(layers * 4, degree + 1), axis=0)) == layers * 4
    assert backbone[0] == backbone[1]


def test_kl_direction_and_full_vocabulary():
    p, q = np.array([.125,.25,.625]), np.array([.5,.3,.2])
    assert np.isclose(relative_entropy(np.log(p),np.log(q)),np.sum(p*np.log(p/q)))
    assert np.isclose(relative_entropy(np.log(p),np.log(p)),0)
    assert not np.isclose(relative_entropy(np.log(q),np.log(p)),np.sum(p*np.log(p/q)))


def test_cold_teacher_draws_and_evaluation_match_full_temperature_distribution():
    from experiments.bottom_up.random_teacher import forward

    graph, params, _ = teacher("exp", 11)
    uniforms = np.random.default_rng(102).random((64, 4), dtype=np.float32)
    tokens, _ = decoder(graph, "exp", 0.1)(params, np.arange(4, dtype=np.int32), uniforms)
    logits = np.asarray(nnx.merge(graph, params)(tokens[:, :-1], deterministic=True), dtype=np.float64)
    scaled = logits / 0.1
    expected = scaled - np.logaddexp.reduce(scaled, axis=-1, keepdims=True)
    np.testing.assert_allclose(forward(graph, 0.1)(params, tokens[:, :-1]), expected, atol=8e-6, rtol=0)
    draws = (uniforms.T[:, :, None] >= np.exp(expected).cumsum(axis=-1)).sum(axis=-1).clip(max=127)
    np.testing.assert_array_equal(tokens[:, 1:], draws)


@pytest.mark.parametrize("fixed_coefficients", ([0.0, 1.0, 0.0, 0.0, 0.0], [1.0, 1.0, -1.0, 0.0, 0.0]))
def test_narrow_fixed_polynomial_teacher_parity_and_shared_backbone(fixed_coefficients):
    arch = dict(num_layers=2, degree=4, hidden_size=32, num_heads=1,
                qk_head_dim=4, value_head_dim=32, intermediate_size=96, vocab_size=64)
    uniforms = np.random.default_rng(4242).random((64, 3), dtype=np.float32)
    start = np.array([0, 17, 63], dtype=np.int32)
    exp_g, exp_p, exp_id = teacher("exp", 11, **arch)
    poly_g, poly_p, poly_id = teacher("poly", 11, **arch, fixed_coefficients=fixed_coefficients)
    assert exp_id["backbone_sha256"] == poly_id["backbone_sha256"]
    assert exp_id["architecture"] == arch and poly_id["architecture"] == arch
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
