"""Coefficient substeps advance Adam K times per outer learning-rate value."""
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from scaffolds.transformer.configs import Config, ModelConfig, OptimConfig, validate_config
from scaffolds.transformer.training.coefficient_release import schedule_count
from scaffolds.transformer.training.optim import (
    CoefficientSubstepOptimizer, make_learning_rate_schedule, make_optimizer, split_coefficient_params,
)


def substep_config(family, mode="split", *, decay_kernel=False):
    config = Config()
    query = family != "static"
    config.model = ModelConfig(
        attention_backend="blocked", attention_degree=4, attention_normalization=False,
        attention_output_scaling="head_rms_norm",
        attention_coefficients="learned", attention_coefficient_sharing="per_head",
        attention_coefficient_conditioning="query" if query else "static",
        attention_coefficient_activation="tanh" if query else "identity",
        attention_coefficient_kernel_weight_decay=decay_kernel,
        attention_coefficient_parameterization="sum_of_squares" if family == "sos" else "direct",
        attention_score_transform="softplus" if family == "sos" else "identity",
        attention_score_prefactor="exp" if family == "sos" else "none",
    )
    config.data.batch_size = 6
    config.optim = OptimConfig(
        coefficient_substeps=3, coefficient_batch_mode=mode, grad_clip_norm=0.5,
        total_steps=5, warmup_steps=2, learning_rate=0.1, min_learning_rate=0.01, weight_decay=0.2,
    )
    validate_config(config)
    return config


def toy_params(family):
    names = (("polynomial_coefficients",) if family == "static" else
             ("query_polynomial_bias", "query_polynomial_kernel", "query_polynomial_amplitude"))
    return nnx.State({
        **{name: nnx.Param(jnp.ones(2)) for name in names},
        "layer": {"kernel": nnx.Param(jnp.ones(2)), "bias": nnx.Param(jnp.ones(2)),
                  "scale": nnx.Param(jnp.ones(2), weight_decay=False)},
        "qk_norm_log_scale": nnx.Param(jnp.ones(2), weight_decay=False),
    })


@pytest.mark.parametrize("family, mode, decay_kernel", [
    ("static", "split", False), ("query", "repeat", False), ("sos", "split", True),
])
def test_each_substep_applies_the_outer_lr_and_its_own_weight_decay_mask(family, mode, decay_kernel):
    config = substep_config(family, mode, decay_kernel=decay_kernel)
    schedule = make_learning_rate_schedule(config)
    tx = make_optimizer(config)
    assert isinstance(tx, CoefficientSubstepOptimizer) and (tx.substeps, tx.batch_mode) == (3, mode)
    params = toy_params(family)
    state = tx.init(params)
    coefficients, backbone = split_coefficient_params(params)
    assert set(coefficients) == set(params) - {"layer", "qk_norm_log_scale"}
    assert jax.tree.structure(nnx.merge_state(coefficients, backbone)) == jax.tree.structure(params)
    for group, subset, frequency in (("coefficients", coefficients, tx.substeps), ("backbone", backbone, 1)):
        opt_state = getattr(state, group)
        update = jax.jit(getattr(tx, group).update)
        grads = jax.tree.map(jnp.ones_like, subset)
        for count in range(config.optim.total_steps * frequency):
            updates, opt_state = update(grads, opt_state, subset)
            lr = float(schedule(count // frequency))
            # Constant positive gradients give a bias-corrected Adam direction of one.
            values = dict(nnx.to_flat_state(subset))
            for path, variable in nnx.to_flat_state(updates):
                decay = (path == ("layer", "kernel") or (path == ("query_polynomial_kernel",) and decay_kernel))
                value = values[path][...]
                expected = -lr * (1 + (config.optim.weight_decay * value if decay else 0))
                np.testing.assert_allclose(variable[...], expected, atol=2e-7)
            subset = optax.apply_updates(subset, updates)
            assert int(schedule_count(opt_state)) == count + 1
            adam = opt_state[1][0]
            assert int(adam.count) == count + 1
            # Both groups exceed the clip threshold. Their moments must reflect
            # the group's own clipped gradient, even on the zero-LR warmup step.
            expected_norm = config.optim.grad_clip_norm * (1 - config.optim.beta1 ** (count + 1))
            np.testing.assert_allclose(optax.tree.norm(adam.mu), expected_norm, rtol=1e-6)


def test_incomplete_coefficients_and_single_update_are_rejected():
    tx = make_optimizer(substep_config("query"))
    params = toy_params("query")
    with pytest.raises(RuntimeError, match="fresh gradients"):
        tx.update(params, tx.init(params), params)
    del params["query_polynomial_kernel"]
    with pytest.raises(ValueError, match="complete static or query"):
        tx.init(params)
