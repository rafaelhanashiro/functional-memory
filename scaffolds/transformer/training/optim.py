from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from scaffolds.transformer.attention.parameters import attention_parameter_specs
from scaffolds.transformer.configs import Config
from scaffolds.transformer.training.coefficient_release import (
    QUERY_COEFFICIENTS, STATIC_COEFFICIENTS, CoefficientReleaseOptimizer, coefficient_release,
)


def split_coefficient_params(params):
    """Split an NNX parameter or gradient tree at the model's top-level coefficient arrays."""
    names = STATIC_COEFFICIENTS + QUERY_COEFFICIENTS
    return nnx.split_state(params, lambda path, _: path[0] in names, ...)


class CoefficientSubstepState(NamedTuple):
    coefficients: optax.OptState
    backbone: optax.OptState


@dataclass(frozen=True)
class CoefficientSubstepOptimizer:
    """Two AdamW states with independent clipping and moment counts, sharing the backbone LR schedule."""

    substeps: int
    batch_mode: str
    coefficients: optax.GradientTransformation
    backbone: optax.GradientTransformation

    def init(self, params):
        coefficients, backbone = split_coefficient_params(params)
        if set(coefficients) not in (set(STATIC_COEFFICIENTS), set(QUERY_COEFFICIENTS)) or not backbone:
            raise ValueError("Coefficient substeps require a backbone and a complete static or query coefficient set")
        return CoefficientSubstepState(self.coefficients.init(coefficients), self.backbone.init(backbone))

    def update(self, updates, state, params=None):
        raise RuntimeError("Coefficient substeps require fresh gradients at each substep. "
                           "Use the training loop instead of a single apply_gradients call.")


def make_learning_rate_schedule(config: Config):
    if config.optim.warmup_steps == 0 and config.optim.learning_rate == config.optim.min_learning_rate:
        return optax.constant_schedule(config.optim.learning_rate)
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=config.optim.learning_rate,
        warmup_steps=config.optim.warmup_steps,
        decay_steps=max(1, config.optim.cosine_decay_steps or config.optim.total_steps),
        end_value=config.optim.min_learning_rate,
    )


def make_optimizer(config: Config):
    schedule = make_learning_rate_schedule(config)
    excluded = frozenset(
        spec.name for spec in attention_parameter_specs(config.model) if not spec.weight_decay
    )
    optim = config.optim
    decay_mask = partial(attention_weight_decay_mask, excluded_names=excluded)
    substeps = optim.coefficient_substeps

    def make_adam(rate, *, projection=1.0, readout=1.0, static=1.0, match_decay=False):
        # Match Optax AdamW's transform order and state for existing recipes.
        transforms = [optax.scale_by_adam(b1=optim.beta1, b2=optim.beta2)]
        if projection != 1.0 or readout != 1.0 or static != 1.0:
            def scale_direction(updates, params):
                def scale_parameter(path, value):
                    keys = tuple(entry.key for entry in path if isinstance(entry, jax.tree_util.DictKey))
                    if keys and keys[0] in STATIC_COEFFICIENTS:
                        return static * value
                    if keys and keys[0] == "query_polynomial_kernel":
                        return projection * value
                    return readout * value if keys and keys[0] in QUERY_COEFFICIENT_READOUTS else value

                return jax.tree.map_with_path(scale_parameter, updates)

            transforms.append(optax.stateless(scale_direction))
        if match_decay:
            # Add the signed decay update AFTER the adaptive step has its LR.
            # (1 + fraction)^K = 1 - eta * weight_decay, including at eta = 0.
            def fraction(count):
                return jnp.expm1(jnp.log1p(-rate(count) * optim.weight_decay) / substeps)

            return optax.chain(*transforms, optax.scale_by_learning_rate(rate),
                               optax.add_decayed_weights(fraction, mask=decay_mask))
        return optax.chain(*transforms, optax.add_decayed_weights(optim.weight_decay, mask=decay_mask),
                           optax.scale_by_learning_rate(rate))

    if substeps > 1:
        adam = make_adam(schedule)
        coefficient_adam = make_adam(
            lambda count: schedule(count // substeps),
            static=optim.static_coefficient_learning_rate_scale,
            projection=optim.query_projection_learning_rate_scale,
            readout=optim.query_coefficient_learning_rate_scale,
            match_decay=optim.coefficient_substep_decay == "per_backbone",
        )
        clip = optax.clip_by_global_norm(config.optim.grad_clip_norm)
        return CoefficientSubstepOptimizer(
            substeps=substeps, batch_mode=config.optim.coefficient_batch_mode,
            coefficients=optax.chain(clip, coefficient_adam), backbone=optax.chain(clip, adam),
        )
    adam = make_adam(schedule, projection=optim.query_projection_learning_rate_scale)
    if (config.continuation.parent_checkpoint and config.continuation.optimizer == "parent"
            and continuation_introduces_parameters(config)):
        # Newly introduced parameters have their own Adam clock; using the backbone's
        # old count with zero moments would misapply bias correction. They may also
        # use their own constant learning rate. A fork (optimizer: fresh) restarts every
        # parameter's AdamW together, so it keeps the plain optimizer and its state layout.
        # Weight decay follows each array's declaration, as in pretraining: only arrays
        # declared with decay (the query coefficient projection W under
        # attention_coefficient_kernel_weight_decay, or the forget gate's w_alpha) decay.
        new_rate = config.continuation.new_parameter_learning_rate
        coefficient_adam = make_adam(schedule if new_rate is None else optax.constant_schedule(new_rate))
        backbone_adam = adam

        def init(params):
            coefficients, backbone = split_continuation_parameters(params)
            return ContinuationAdamState(backbone_adam.init(backbone), coefficient_adam.init(coefficients))

        def update(updates, state, params=None):
            coefficient_grads, backbone_grads = split_continuation_parameters(updates)
            coefficient_params, backbone_params = split_continuation_parameters(params)
            backbone_updates, backbone_state = backbone_adam.update(backbone_grads, state.backbone, backbone_params)
            coefficient_updates, coefficient_state = coefficient_adam.update(
                coefficient_grads, state.coefficients, coefficient_params)
            return nnx.State.merge(backbone_updates, coefficient_updates), ContinuationAdamState(
                backbone_state, coefficient_state)

        adam = optax.GradientTransformation(init, update)
    query_scale = config.optim.query_coefficient_learning_rate_scale
    if query_scale != 1.0:
        adam_update = adam.update

        def update_query_coefficients(updates, state, params=None):
            # Scale Adam's completed update, after global clipping and moment
            # normalization. Multiplying raw gradients would not multiply Adam's LR.
            updates, state = adam_update(updates, state, params)

            def scale_parameter(path, value):
                keys = tuple(entry.key for entry in path if isinstance(entry, jax.tree_util.DictKey))
                return value * query_scale if keys and keys[0] in QUERY_COEFFICIENT_READOUTS else value

            return jax.tree.map_with_path(scale_parameter, updates), state

        # The multiplier has no state. Keep the original optimizer state layout,
        # moments, and counters, including the unchanged default checkpoint format.
        adam = optax.GradientTransformation(adam.init, update_query_coefficients)
    order_rule = ORDER_LEARNING_RATES.get(config.optim.coefficient_order_learning_rate)
    if order_rule is not None:
        order_scales = jnp.asarray([order_rule(order) for order in config.model.attention_coefficient_orders],
                                   jnp.float32)
        order_update = adam.update

        def update_order_gates(updates, state, params=None):
            # Scale Adam's completed update, weight decay included, after global clipping: each gate array's last
            # axis holds one coefficient order, and gate r takes its rule's multiple of the learning rate.
            updates, state = order_update(updates, state, params)

            def scale_parameter(path, value):
                keys = tuple(entry.key for entry in path if isinstance(entry, jax.tree_util.DictKey))
                return value * order_scales.astype(value.dtype) if keys and keys[0] in ORDER_GATES else value

            return jax.tree.map_with_path(scale_parameter, updates), state

        # Stateless, like the query multiplier: the optimizer state and checkpoint format are unchanged.
        adam = optax.GradientTransformation(adam.init, update_order_gates)
    optimizer = optax.chain(optax.clip_by_global_norm(config.optim.grad_clip_norm), adam)
    release = coefficient_release(config)
    if release is None:
        return optimizer
    # Frozen coefficient entries lose their gradients before clipping and their final
    # updates after AdamW (training/coefficient_release.py). The release reads the
    # schedule's own count and adds no optimizer state.
    return CoefficientReleaseOptimizer(optimizer, release)


class ContinuationAdamState(NamedTuple):
    backbone: object
    coefficients: object


QUERY_COEFFICIENT_READOUTS = frozenset({"query_polynomial_bias", "query_polynomial_amplitude"})
# The diagonal sigmoid query gates, w_r and b_r of sigmoid(w_r . x + b_r), each indexed by order on its last axis.
ORDER_GATES = frozenset({"query_polynomial_kernel", "query_polynomial_bias"})
# optim.coefficient_order_learning_rate: gate r's multiple of the learning rate under each rule ("constant": 1).
ORDER_LEARNING_RATES = {"two_over_order": lambda order: 2.0 / order, "order_over_two": lambda order: order / 2.0}


# The arrays a continuation can introduce beside its fixed-Taylor parent: learned static or
# query coefficients, the per-token query scale gate, and the forget gate.
CONTINUATION_PARAMETERS = frozenset({
    "polynomial_coefficients", "query_polynomial_bias", "query_polynomial_kernel",
    "query_polynomial_amplitude", "query_polynomial_mixing",
    "qk_norm_token_scale_kernel", "qk_norm_token_scale_amplitude",
    "forget_gate_kernel", "forget_gate_key_kernel", "forget_gate_log_rate", "forget_gate_dt_bias",
    "forget_gate_bias",
})


def continuation_introduces_parameters(config) -> bool:
    """Whether the recipe adds parameter arrays that its parent checkpoint lacks."""
    if config.continuation.preserve_all_parameters:
        return False
    return (config.model.attention_coefficients == "learned"
            or getattr(config.model, "qk_norm_token_scale", "none") != "none"
            or getattr(config.model, "attention_forget_gate", False))


def split_continuation_parameters(params):
    """Separate the introduced coefficient or token-scale parameters from the retained backbone."""
    return params.split(lambda path, _: path[0] in CONTINUATION_PARAMETERS, ...)


def attention_weight_decay_mask(params, *, excluded_names):
    """Exclude biases, role-tagged parameters, and mechanism-owned exceptions.

    Embeddings and normalization modules mark their parameters with
    ``weight_decay=False``. This handles multidimensional normalization scales
    without assuming that every matrix should decay. Biases follow NNX's
    ``bias`` parameter name, wherever the module lives in the model tree.
    """
    def mask_parameter(path, parameter):
        keys = tuple(entry.key for entry in path if isinstance(entry, jax.tree_util.DictKey))
        decay = not keys or (keys[0] not in excluded_names and keys[-1] != "bias")
        if isinstance(parameter, nnx.Param):
            decay = decay and parameter.get_metadata("weight_decay", True)
        # Keep variable wrappers and their metadata so the mask has exactly the
        # same tree structure as parameters, gradients, and optimizer moments.
        return jax.tree.map(lambda _: decay, parameter)

    return jax.tree.map_with_path(
        mask_parameter, params, is_leaf=lambda value: isinstance(value, nnx.Param),
    )


def quadratic_weight_decay_mask(params):
    """Historical helper retained for callers of the learned-quadratic API."""
    return attention_weight_decay_mask(params, excluded_names={"quadratic_coefficients"})
