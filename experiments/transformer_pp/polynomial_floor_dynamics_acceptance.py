"""Qualify raw degree-eight query polynomials initialized to T8 or to a common square."""
import argparse
from dataclasses import replace
from functools import partial
from hashlib import sha256
from math import factorial
from pathlib import Path

import numpy as np

from experiments.transformer_pp.key_width_acceptance import flat_initial_parameters
from scaffolds.transformer.acceptance import attention_spec, main as shared_acceptance
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.configs.base import validate_config
from scaffolds.transformer.configs.loader import config_to_dict

RUNS = Path(__file__).resolve().parent / "runs"
PARENT = "reeefbcc19abf"
PARENT_SHA256 = "7d3fca30ff8fb22520f5bdb6df9bffc3a962b2dc5ab539436a17b4d2b0e3d326"
MATCHED = "squared_half_taylor"
ARMS = {
    ("sum_of_squares", "taylor"): "dynamics-raw-sos-taylor-m8",
    ("single_square", MATCHED): "dynamics-raw-query-single-square-m8",
    ("sum_of_two", MATCHED): "dynamics-raw-query-additive-pair-m8",
    ("direct", MATCHED): "dynamics-raw-query-direct-m8",
    ("sum_of_squares", MATCHED): "dynamics-raw-query-sos-m8",
}
COORDINATES = {"direct": 9, "single_square": 5, "sum_of_two": 18, "sum_of_squares": 9}
READOUT = {"query_polynomial_bias", "query_polynomial_amplitude", "query_polynomial_kernel"}


def parent_config():
    path = RUNS / PARENT / "config.yaml"
    if sha256(path.read_bytes()).hexdigest() != PARENT_SHA256:
        raise ValueError(f"Changed source recipe {PARENT}")
    return load_config(path)


def recipe(parameterization, initialization):
    if (parameterization, initialization) not in ARMS:
        raise ValueError(f"Unknown diagnostic arm {(parameterization, initialization)}")
    parent = parent_config()
    scale = "factorial" if parameterization == "direct" else "none"
    return replace(parent, model=replace(
        parent.model, attention_coefficient_parameterization=parameterization,
        attention_coefficient_initialization=initialization, attention_coefficient_scale=scale,
        attention_coefficient_amplitude_scale=scale, attention_head_rms_prescale="max_abs",
    ), train=replace(parent.train, gradient_event_capture=True, query_gradient_dynamics=True,
                     first_token_floor_diagnostics=True))


def check_recipe(config):
    validate_config(config)
    expected = recipe(config.model.attention_coefficient_parameterization,
                      config.model.attention_coefficient_initialization)
    identity_fields = ("workdir", "checkpoint_dir", "wandb_run_name", "source_commit")
    expected.train = replace(expected.train, **{k: getattr(config.train, k) for k in identity_fields})
    if config_to_dict(config) != config_to_dict(expected):
        raise ValueError(f"Recipe differs from its {PARENT} diagnostic arm")


def check_initialization(config):
    """Check actual model arrays and all effective monomials returned by its ordinary forward path."""
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from scaffolds.transformer.models import build_model

    check_recipe(config)
    form = config.model.attention_coefficient_parameterization
    init = config.model.attention_coefficient_initialization
    key = jax.random.PRNGKey(config.train.seed)
    model = build_model(replace(config.model, attention_backend="blocked"),
                        nnx.Rngs(params=key, dropout=jax.random.fold_in(key, 0)))
    actual = {"/".join(str(part) for part in path): np.asarray(value[...])
              for path, value in nnx.to_flat_state(nnx.state(model, nnx.Param))}
    original = flat_initial_parameters(parent_config())
    if set(actual) != set(original):
        raise ValueError("Backbone or readout parameter names changed")
    for path, array in actual.items():
        if path not in READOUT or init == "taylor":
            np.testing.assert_array_equal(array, original[path], err_msg=path)
    bias = actual["query_polynomial_bias"]
    if bias.shape != (config.model.num_layers, config.model.num_heads, COORDINATES[form]):
        raise ValueError(f"Unexpected native generator dimensions {bias.shape}")
    np.testing.assert_array_equal(actual["query_polynomial_amplitude"], np.zeros_like(bias))
    if form == "sum_of_two":
        weight = actual["query_polynomial_kernel"]
        if np.array_equal(weight[..., :9], weight[..., 9:]):
            raise ValueError("The two query projections are identical")
    _, coefficients = model(jnp.asarray([[1, 2, 3, 5]], jnp.int32), return_coefficients=True)
    coefficients = np.asarray(coefficients)
    if init == "taylor":
        expected = np.array([1 / factorial(r) for r in range(9)])
    else:
        half = np.array([1 / (2**r * factorial(r)) for r in range(5)])
        expected = np.convolve(half, half)
    np.testing.assert_allclose(coefficients, np.broadcast_to(expected, coefficients.shape),
                               atol=2.e-9, rtol=3.e-5)
    return dict(source=PARENT, shared_initial_backbone_arrays=len(actual) - len(READOUT),
                original_generator_identical=init == "taylor", native_coordinates=bias.shape[-1],
                effective_coefficients=coefficients[0, 0, 0, 0].tolist())


def check_pilot(config, outcome, validation, *, pilot_directory):
    """Verify the full training batch produced native-gradient, geometry, and first-position evidence."""
    n = COORDINATES[config.model.attention_coefficient_parameterization]
    layers, heads = config.model.num_layers, config.model.num_heads
    errors = {}
    with np.load(pilot_directory / "query_dynamics_queries_000001.npz") as data:
        for role in ("bias", "amplitude"):
            for key in (f"train_{role}_relative_error", f"train_{role}_geometry_relative_error",
                        f"{role}_training_replay_relative_error"):
                errors[key] = float(data[key])
                if not np.isfinite(errors[key]) or errors[key] > .025:
                    raise ValueError(f"Inaccurate gradient decomposition: {key}={errors[key]}")
            signed, mass = data[f"train_{role}_signed"], data[f"train_{role}_abs"]
            if (signed.shape != (layers, heads, n) or not np.isfinite(mass).all()
                    or mass.max() <= 0 or not (np.abs(signed) <= mass * 1.0001 + 1.e-8).all()):
                raise ValueError(f"Invalid {role} gradient coordinates")
        for field in ("weight", "weight_gradient", "pre_output_rms", "bias_jacobian_rms", "bias_gradient_l2"):
            array = data[f"train_first_token_{field}"]
            if array.shape != (layers, config.data.batch_size, heads) or not np.isfinite(array).all():
                raise ValueError(f"Missing first-position measurements for {field}")
        replay_rms = data["train_first_token_pre_output_rms"]
        replay_below = (np.square(replay_rms) < config.model.rms_norm_eps).sum(axis=1)
        batch_hash = str(data["train_batch_sha256"])
    with np.load(pilot_directory / f"query_dynamics_updates_{outcome['final_step']:06d}.npz") as data:
        counts, below, minimum = (data[k] for k in (
            "first_token_count", "first_token_below_floor_count", "first_token_rms_min"))
        if (counts.shape != (len(data["steps"]), layers, heads) or below.shape != counts.shape
                or minimum.shape != counts.shape or not (counts == config.data.batch_size).all()
                or not ((below >= 0) & (below <= counts)).all()
                or not np.isfinite(minimum).all() or (minimum < 0).any()):
            raise ValueError("Incomplete per-update first-position floor measurements")
        if data["steps"][0] != 1:
            raise ValueError("Pilot diagnostic archive starts after the first gradient step")
        # The replay and training kernels have different microbatch sizes. Record agreement
        # with the live measurements in addition to the independent gradient checks.
        floor_audit = dict(training_first_token_below_floor=int(below[0].sum()),
                          replay_first_token_below_floor=int(replay_below.sum()),
                          max_per_head_below_floor_count_difference=int(np.abs(replay_below - below[0]).max()),
                          max_per_head_minimum_rms_difference=float(np.abs(replay_rms.min(axis=1) - minimum[0]).max()))
        for name in ("bias_grad", "bias_delta", "amplitude_grad", "amplitude_delta",
                     "kernel_grad_l2", "kernel_delta_l2"):
            if data[name].shape != (len(data["steps"]), layers, heads, n) or not np.isfinite(data[name]).all():
                raise ValueError(f"Missing per-update gradient or displacement: {name}")
    with np.load(pilot_directory / "query_dynamics_parameters_000001.npz") as data:
        if not READOUT.issubset(data.files):
            raise ValueError("Missing learned parameter snapshot")
    return dict(first_training_batch_sha256=batch_hash, native_coordinates=n, **floor_audit, **errors)


def experiment_spec(config, *, entry_module, pilot_directory=None):
    check_recipe(config)
    shared = attention_spec(config, entry_module=entry_module)
    return replace(shared, check_config=check_recipe, required_backend="mosaic",
                   check_initialization=check_initialization,
                   check_pilot=partial(check_pilot, pilot_directory=pilot_directory),
                   cpu_tests=(*shared.cpu_tests, "scaffolds/transformer/tests/test_query_gradient_dynamics.py",
                              "scaffolds/transformer/tests/test_polynomial_first_token_probe.py",
                              "scaffolds/transformer/tests/test_query_polynomial_readouts.py",
                              "experiments/transformer_pp/tests/test_polynomial_floor_dynamics_acceptance.py"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--directory", type=Path)
    directory = parser.parse_known_args()[0].directory
    shared_acceptance(partial(experiment_spec, entry_module=__name__,
                              pilot_directory=directory / "pilot" if directory else None))
