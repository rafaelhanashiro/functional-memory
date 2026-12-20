"""Static and query-conditioned learning rates for four split coefficient updates."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from scaffolds.transformer.configs import config_to_dict, validate_config
from scaffolds.transformer.configs.loader import config_dicts_equal
from scaffolds.transformer.tests.test_coefficient_substep_optimizer import substep_config, toy_params
from scaffolds.transformer.training.optim import make_learning_rate_schedule, make_optimizer, split_coefficient_params


def _split_config(family, readout, projection=1.0):
    config = substep_config(family, decay_kernel=family != "static")
    config.data.batch_size = 8
    config.model.attention_degree = 8
    optim = config.optim
    optim.coefficient_substeps = 4
    optim.weight_decay = 0.1
    if family == "static":
        optim.static_coefficient_learning_rate_scale = readout
    else:
        optim.query_coefficient_learning_rate_scale = readout
        optim.query_projection_learning_rate_scale = projection
        if (readout, projection) != (1., 1.):
            optim.coefficient_substep_decay = "per_backbone"
    validate_config(config)
    return config


@pytest.mark.parametrize("family", ["query", "sos"])
@pytest.mark.parametrize("readout,projection", [
    (0.5, 0.25), (0.5, 0.125), (0.25, 0.5), (0.125, 0.5), (1., 1.),
], ids=["B", "C", "D", "E", "legacy"])
def test_split_rates_and_cumulative_projection_decay(family, readout, projection):
    _check_split_updates(family, readout, projection)


@pytest.mark.parametrize("scale", [0.5, 0.25, 0.125])
def test_static_split_rates(scale):
    # B and C differ only on the projection, which Static does not have.
    _check_split_updates("static", scale, 1.0)


def _check_split_updates(family, readout, projection):
    config = _split_config(family, readout, projection)
    optim = config.optim
    legacy = (readout, projection) == (1., 1.)

    params = toy_params(family)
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
        if family != "static":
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
        if family != "static":
            expected_kernel = before * (shrink ** 4 if legacy else shrink)
            np.testing.assert_allclose(coefficients[kernel][0], expected_kernel, rtol=3e-7)

        # The backbone still takes one full-rate AdamW update with ordinary decay.
        updates, backbone_state = tx.backbone.update(jax.tree.map(jnp.ones_like, backbone), backbone_state, backbone)
        expected = -lr * (1 + optim.weight_decay * backbone["layer"]["kernel"][...])
        np.testing.assert_allclose(updates["layer"]["kernel"][...], expected, rtol=2e-6)
        backbone = optax.apply_updates(backbone, updates)


def test_static_rate_defaults_to_one_for_legacy_checkpoints():
    config = _split_config("static", 1.0)
    legacy = config_to_dict(config)
    assert legacy["optim"].pop("static_coefficient_learning_rate_scale") == 1.0
    assert config_dicts_equal(legacy, config_to_dict(config))
    config.optim.static_coefficient_learning_rate_scale = 0.25
    assert not config_dicts_equal(legacy, config_to_dict(config))


@pytest.mark.parametrize("scale", [0, -1, float("nan"), float("inf"), True, "0.25"])
def test_static_rate_must_be_finite_and_positive(scale):
    config = _split_config("static", 0.25)
    config.optim.static_coefficient_learning_rate_scale = scale
    with pytest.raises(ValueError, match="static_coefficient_learning_rate_scale"):
        validate_config(config)


@pytest.mark.parametrize("family", ["static", "sos"])
@pytest.mark.parametrize("count,mode", [(1, "split"), (4, "repeat")])
def test_static_and_sos_rates_require_multiple_split_updates(family, count, mode):
    config = _split_config(family, 0.25)
    config.optim.coefficient_substeps = count
    config.optim.coefficient_batch_mode = mode
    if count == 1:
        config.optim.coefficient_substep_decay = "per_substep"
    with pytest.raises(ValueError, match="learning_rate_scale"):
        validate_config(config)


@pytest.mark.parametrize("family,field", [
    ("static", "query_coefficient_learning_rate_scale"),
    ("static", "query_projection_learning_rate_scale"),
    ("query", "static_coefficient_learning_rate_scale"),
    ("sos", "static_coefficient_learning_rate_scale"),
])
def test_split_rejects_rates_for_absent_parameters(family, field):
    config = _split_config(family, 1.0)
    setattr(config.optim, field, 0.25)
    with pytest.raises(ValueError, match=field):
        validate_config(config)


def test_sos_split_projection_rate_requires_matched_decay():
    config = _split_config("sos", 1.0, 0.5)
    config.optim.coefficient_substep_decay = "per_substep"
    with pytest.raises(ValueError, match="query_projection_learning_rate_scale"):
        validate_config(config)
