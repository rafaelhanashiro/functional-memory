"""Analytic causal signed-value sums and explicit treatment of undefined directions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.transformer_pp.signed_value_measures import signed_value_measures, summarize_signed_values


def as_head(values):
    return jnp.array(values, dtype=jnp.bfloat16)[None, :, None, :]


def test_signed_vector_decomposition_on_known_values():
    q = as_head([[1], [1], [1]])
    k = as_head([[1], [-1], [1]])
    v = as_head([[2, 0], [0, 1], [1, 1]])
    full = as_head([[2, 0], [2, -1], [3, 0]])
    pos = as_head([[2, 0], [2, 0], [3, 1]])
    gain = jnp.array([[1, 2]], dtype=jnp.float32)

    def measured(q, k, v, native):
        return signed_value_measures(q, k, v, jnp.array([[0, 1]]), gain, native_output=native,
                                     query_block_size=2)

    result = summarize_signed_values(jax.jit(measured)(q, k, v, full))
    assert result["causal_entry_count"] == 6
    assert result["negative_entry_count"] == 2
    assert result["negative_mass_fraction"] == pytest.approx(2 / 6)
    assert result["mean_row_negative_mass_fraction"] == pytest.approx((0 + 1/2 + 1/3) / 3)
    assert result["negative_to_native_rms"] == pytest.approx(np.sqrt(2 / 18))
    assert result["mean_negative_to_native_norm"] == pytest.approx((1 / np.sqrt(5) + 1/3) / 3)
    assert result["reconstruction_relative_rms"] == 0
    assert result["mean_post_rms_reconstruction_relative_change"] == 0

    # Independent dense normalization with the unequal checkpoint channel gains.
    def normalized(x):
        x = np.array(x[0, :, 0], dtype=np.float32)
        scaled = x / np.sqrt((x*x).mean(axis=-1, keepdims=True) + 1e-6) * np.asarray(gain)
        return np.array(scaled.astype(jnp.bfloat16), dtype=np.float32)
    native, clipped = normalized(full), normalized(pos)
    changes = np.linalg.norm(native-clipped, axis=-1) / np.linalg.norm(native, axis=-1)
    assert result["mean_post_rms_relative_change"] == pytest.approx(changes.mean(), abs=1e-6)
    assert result["post_rms_change_over_10pct_fraction"] == pytest.approx((changes > .10).mean())
    assert result["post_rms_relative_rms"] == pytest.approx(np.linalg.norm(native-clipped) / np.linalg.norm(native))
    cosine = (native * clipped).sum(axis=-1) / (np.linalg.norm(native, axis=-1) * np.linalg.norm(clipped, axis=-1))
    assert result["mean_post_rms_cosine"] == pytest.approx(cosine.mean())


def test_zero_and_negative_heads_and_bf16_transport():
    q = jnp.ones((1, 2, 3, 1), dtype=jnp.bfloat16)
    coeff = jnp.array([[.999], [0], [-.313]], jnp.float32)
    stats = signed_value_measures(q, q, q, coeff, jnp.ones((3, 1)))
    assert stats["negative_mass"].shape == (1, 3)
    np.testing.assert_allclose(stats["absolute_mass"][0], 3*np.abs(np.asarray(coeff.astype(jnp.bfloat16),
                                                                              dtype=np.float32)[:, 0]))
    all_negative = summarize_signed_values({k: v[:, 2] for k, v in stats.items()})
    assert all_negative["negative_entry_fraction"] == 1
    assert all_negative["negative_to_native_rms"] == 1
    assert all_negative["post_rms_change_over_10pct_fraction"] == 1
    assert all_negative["mean_post_rms_relative_change"] == 1
    assert all_negative["mean_post_rms_cosine"] is None
    zero = summarize_signed_values({k: v[:, 1] for k, v in stats.items()})
    assert zero["mean_post_rms_relative_change"] is None
    assert zero["negative_mass_fraction"] is None
    assert zero["mass_row_count"] == 0
    positive = summarize_signed_values({k: v[:, 0] for k, v in stats.items()})
    assert positive["negative_mass_fraction"] == 0
    assert positive["mean_post_rms_relative_change"] == 0
    assert positive["mean_post_rms_cosine"] == 1
