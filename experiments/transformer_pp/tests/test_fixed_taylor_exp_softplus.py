"""Check the fixed attention layer and its production Mosaic kernel at degree eight."""
from dataclasses import replace
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.transformer_pp.fixed_taylor_exp_softplus_acceptance import CONTROL, check_recipe, recipe
from scaffolds.transformer.attention import multihead
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.models import build_model
from scaffolds.transformer.tests.test_mosaic_score_prefactor import (
    _assert_all, _inputs, _numpy_fp64, _production, _vjp,
)


def test_recipe_and_fixed_coefficients_reaching_the_kernel(monkeypatch):
    config = recipe()
    check_recipe(config)
    assert (config.model.qk_head_dim, config.model.attention_degree, config.model.attention_backend) == (64, 8, "mosaic")
    with pytest.raises(ValueError, match="fixed Taylor"):
        check_recipe(replace(config, optim=replace(config.optim, learning_rate=0.001)))

    small = dict(attention_backend="blocked", hidden_size=64, num_heads=1, num_kv_heads=1,
                 intermediate_size=128, vocab_size=32, max_seq_len=8, num_layers=1)
    original = multihead.attention_core
    seen = []

    def checked(q, k, v, **kwargs):
        assert (kwargs["score_transform"], kwargs["score_prefactor"]) == ("softplus", "exp")
        seen.append(np.asarray(kwargs["query_polynomial_coefficients"]))
        return original(q, k, v, **kwargs)

    monkeypatch.setattr(multihead, "attention_core", checked)
    for source in (config, load_config(CONTROL)):
        model = build_model(replace(source.model, **small), source.train.seed)
        logits = model(jnp.arange(8, dtype=jnp.int32)[None, :])
        assert np.isfinite(logits).all()
    assert len(seen) == 2 and seen[0].shape == (1, 8, 1, 9)
    expected = np.array([1 / math.factorial(r) for r in range(9)], dtype=np.float32)
    np.testing.assert_array_equal(seen[0], np.broadcast_to(expected, seen[0].shape))
    # The learned control reconstructs the same coefficients by convolving its initial square factors.
    np.testing.assert_allclose(seen[1], seen[0], rtol=3e-6, atol=0)


@pytest.mark.gpu
def test_fixed_taylor_mosaic_forward_and_gradients():
    """At production context, compare the exact fixed coefficients' outputs and VJPs to dense host FP64."""
    model = recipe().model
    inputs, cotangent = _inputs(model.attention_degree, model.qk_head_dim, "unit", time=model.max_seq_len, heads=1)
    q, k, v, c = inputs
    taylor = jnp.asarray([1 / math.factorial(r) for r in range(model.attention_degree + 1)], jnp.float32)
    operands = (q, k, v, jnp.broadcast_to(taylor, c.shape))
    transform, prefactor = model.attention_score_transform, model.attention_score_prefactor
    actual = jax.jit(partial(_vjp, _production(transform, prefactor, model.attention_degree)))(operands, cotangent)
    expected = _numpy_fp64(transform, prefactor, operands, cotangent)
    _assert_all(actual, expected, "fixed degree-eight Taylor on softplus with exp prefactor")
