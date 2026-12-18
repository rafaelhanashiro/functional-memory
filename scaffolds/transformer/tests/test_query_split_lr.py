"""Independent readout and projection rates for four split coefficient updates."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from scaffolds.transformer.configs import validate_config
from scaffolds.transformer.tests.test_coefficient_substep_optimizer import substep_config, toy_params
from scaffolds.transformer.training.optim import make_learning_rate_schedule, make_optimizer, split_coefficient_params


@pytest.mark.parametrize("readout,projection", [
    (0.5, 0.25), (0.5, 0.125), (0.25, 0.5), (0.125, 0.5), (1., 1.),
], ids=["B", "C", "D", "E", "legacy"])
def test_split_rates_and_cumulative_projection_decay(readout, projection):
    config = substep_config("query", decay_kernel=True)
    config.data.batch_size = 8
    config.model.attention_degree = 8
    optim = config.optim
    optim.coefficient_substeps = 4
    optim.weight_decay = 0.1
    optim.query_coefficient_learning_rate_scale = readout
    optim.query_projection_learning_rate_scale = projection
    legacy = (readout, projection) == (1., 1.)
    if not legacy:
        optim.coefficient_substep_decay = "per_backbone"
    validate_config(config)

    params = toy_params("query")
    tx = make_optimizer(config)
    schedule = make_learning_rate_schedule(config)
    coefficients, backbone = split_coefficient_params(params)
    state, backbone_state = tx.init(params)
    update = jax.jit(tx.coefficients.update)
    # Compute clipped Adam directions independently of both multipliers and decay.
    reference = optax.chain(optax.clip_by_global_norm(optim.grad_clip_norm),
                            optax.scale_by_adam(b1=optim.beta1, b2=optim.beta2))
    ref_state = reference.init(coefficients)
    kernel = "query_polynomial_kernel"
    for step in range(optim.total_steps):
        lr = float(schedule(step))
        shrink = 1 - lr * optim.weight_decay
        before = float(coefficients[kernel][0])
        # Coordinate zero isolates shrinkage. Coordinate one tests fresh gradients,
        # clipping and Adam history while the schedule repeats the outer LR.
        for g in (2., -0.1, -1., 0.2):
            grads = jax.tree.map(lambda _: jnp.array([0., g]), coefficients)
            directions, ref_state = reference.update(grads, ref_state)
            updates, state = update(grads, state, coefficients)
            for name in coefficients:
                scale = projection if name == kernel else readout
                expected = -lr * scale * directions[name][...]
                if name == kernel:
                    decay = (shrink if legacy else shrink ** 0.25) - 1
                    expected += decay * coefficients[name][...]
                np.testing.assert_allclose(updates[name][...], expected, rtol=2e-6, atol=1e-8)
            coefficients = optax.apply_updates(coefficients, updates)
        expected_kernel = before * (shrink ** 4 if legacy else shrink)
        np.testing.assert_allclose(coefficients[kernel][0], expected_kernel, rtol=3e-7)

        # The backbone still takes one full-rate AdamW update with ordinary decay.
        updates, backbone_state = tx.backbone.update(jax.tree.map(jnp.ones_like, backbone), backbone_state, backbone)
        expected = -lr * (1 + optim.weight_decay * backbone["layer"]["kernel"][...])
        np.testing.assert_allclose(updates["layer"]["kernel"][...], expected, rtol=2e-6)
        backbone = optax.apply_updates(backbone, updates)
