"""Qualify the six Transformer++ B1 and gated softmax comparisons on Kennel."""
from dataclasses import replace
from functools import partial
import hashlib
from pathlib import Path

from experiments.transformer_pp.learning_rate_acceptance import EXECUTION_KEYS, MANIFEST_SHA256
from scaffolds.transformer.acceptance import (
    attention_spec, main as run_acceptance, matches_softmax_backbone_initialization,
)
from scaffolds.transformer.configs import config_to_dict, load_config, validate_config

CONTROL = Path(__file__).resolve().parent / "runs/r6a76e7fbde45/config.yaml"
CONTROL_SHA256 = "599dc40917e12a8308ae41fcb39623e1871e43fbd6d35402692d25f02450eee6"
# Mode, initial or fixed R, whether R is learned, multiplier on peak and floor.
CELLS = (
    ("gated_softmax", None, False, 1),
    ("degree8", 6.0, True, 2),
    ("full", 6.0, True, 2),
    ("full", 6.0, False, 2),
    ("full", 8.0, False, 2),
    ("full", 6.0, True, 1),
)
CPU_TESTS = ("experiments/transformer_pp/tests/test_b1_acceptance.py",
             "scaffolds/transformer/tests/test_b1_attention.py")
GPU_TESTS = ("scaffolds/transformer/tests/test_b1_strips.py",)


def recipe(mode, cutoff, learn_cutoff, lr_multiplier, *, backend=None):
    """The reference exponential's shape, data order, initialization and schedule with the requested attention."""
    if (mode, cutoff, learn_cutoff, lr_multiplier) not in CELLS:
        raise ValueError("Unsupported B1 comparison")
    if hashlib.sha256(CONTROL.read_bytes()).hexdigest() != CONTROL_SHA256:
        raise ValueError("The Transformer++ reference recipe r6a76e7fbde45 changed")
    if backend is None:
        backend = "fused" if mode == "full" else "blocked"
    base = load_config(CONTROL)
    model = replace(base.model, attention_backend=backend, attention_blocked_implementation="strips",
                    attention_normalization=mode == "gated_softmax", attention_output_scaling="none",
                    attention_b1=mode, attention_b1_cutoff=cutoff, attention_b1_learn_cutoff=learn_cutoff)
    optim = replace(base.optim, learning_rate=lr_multiplier * base.optim.learning_rate,
                    min_learning_rate=lr_multiplier * base.optim.min_learning_rate)
    # Use the same microbatch for the fused implementation and its blocked controls.
    train = replace(base.train, micro_batch_size=8, gradient_event_capture=False, wandb_run_name=None,
                    wandb_group="transformer_pp")
    config = replace(base, model=model, optim=optim, train=train)
    validate_config(config)
    return config


def check_recipe(config):
    validate_config(config)
    model = config.model
    expected = recipe(model.attention_b1, model.attention_b1_cutoff, model.attention_b1_learn_cutoff,
                      config.optim.learning_rate / 0.001, backend=model.attention_backend)
    actual, expected = config_to_dict(config), config_to_dict(expected)
    for entry in (actual, expected):
        for key in EXECUTION_KEYS:
            entry["train"].pop(key, None)
    if actual != expected:
        changed = [f"{section}.{name}" for section in actual for name, value in actual[section].items()
                   if value != expected[section].get(name)]
        raise ValueError(f"Settings differ from the pinned B1 recipe: {changed}")


def check_initialization(config):
    for name, digest in MANIFEST_SHA256.items():
        if hashlib.sha256(Path(getattr(config.data, name)).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"data.{name} differs from the Transformer++ reference")
    return matches_softmax_backbone_initialization(config)


def check_pilot(config, outcome, validation):
    """Both branches must learn, including the broad branch with zero initial coefficient."""
    import numpy as np

    model = config.model
    summary = validation["attention_diagnostics"]["coefficients"]
    shape = (model.num_layers, model.num_heads)
    channels = 2 if model.attention_b1 == "full" else 1

    def read(field, expected_shape, fields=summary):
        values = np.asarray(fields[field])
        if values.shape != expected_shape or not np.isfinite(values).all():
            raise RuntimeError(f"Invalid B1 pilot diagnostic {field}, expected finite values of shape {expected_shape}")
        return values

    norms = read("kernel_l2", (*shape, channels))
    if np.any(np.max(norms, axis=(0, 1)) <= 0):
        raise RuntimeError("A B1 projection stayed at zero through the pilot")
    result = {"max_kernel_l2_per_branch": np.max(norms, axis=(0, 1)).tolist(),
              "max_output_rms": float(read("output_rms", shape).max())}
    if model.attention_b1 == "gated_softmax":
        if read("min", (*shape, channels), summary["effective_summary"]).min() <= 0:
            raise RuntimeError("The gated softmax pilot produced a nonpositive gate")
    else:
        cutoff = read("cutoff", shape)
        if cutoff.min() <= 0 or (not model.attention_b1_learn_cutoff and np.any(cutoff != model.attention_b1_cutoff)):
            raise RuntimeError("Invalid B1 cutoff in the pilot")
        result.update(min_cutoff=float(cutoff.min()), max_cutoff=float(cutoff.max()))
    return result


def experiment_spec(config, *, entry_module):
    check_recipe(config)
    shared = attention_spec(config, entry_module=entry_module)
    # The shared acceptance spec selects the Triton qualification for fused B1.
    tests = GPU_TESTS if config.model.attention_backend == "blocked" else ()
    return replace(shared, check_config=check_recipe,
                   cpu_tests=(*shared.cpu_tests, *CPU_TESTS), gpu_tests=(*shared.gpu_tests, *tests),
                   check_initialization=check_initialization, check_pilot=check_pilot)


def main(argv=None):
    run_acceptance(partial(experiment_spec, entry_module=__name__), argv)


if __name__ == "__main__":
    main()
