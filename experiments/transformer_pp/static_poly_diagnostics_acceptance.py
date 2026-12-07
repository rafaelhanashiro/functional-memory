"""Qualify the six 2x-LR static polynomial diagnostic and control runs at key width 64."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
import hashlib
from pathlib import Path

import numpy as np

from scaffolds.transformer.acceptance import attention_spec, main as run_acceptance
from scaffolds.transformer.configs import config_to_dict, load_config
from scaffolds.transformer.configs.base import validate_config

CONTROL_RUN = "r5373bdd75d07"
CONTROL_SHA256 = "2f9af45c2f64ddf04a4a521d7fde92904f507566733c0772b3a3a533f10a6cec"
ALLOWED_VARIANTS = (
    "exp_head_scale_2",
    "fixed_log_hinge_e2s",
    "positive_taylor_mixture_m8",
    "bernstein_cosine_m8",
    "exp_cosine",
    "hermite_unit_sos_m12",
)
EXECUTION_KEYS = (
    "workdir",
    "checkpoint_dir",
    "source_commit",
    "wandb_run_name",
    "wandb_group",
    "wandb_dir",
    "wandb_mode",
)
COSINE_BOUND = 1.01


def _control_config():
    path = Path(__file__).parent / "runs" / CONTROL_RUN / "config.yaml"
    if hashlib.sha256(path.read_bytes()).hexdigest() != CONTROL_SHA256:
        raise ValueError(f"Recipe digest changed for control {CONTROL_RUN}")
    return load_config(path)


def recipe(variant: str):
    """Derive one of the six 2x-LR static diagnostic recipes from the pinned Kennel control."""
    if variant not in ALLOWED_VARIANTS:
        raise ValueError(f"Unknown static-poly diagnostic variant {variant!r}; expected one of {ALLOWED_VARIANTS}")
    control = _control_config()
    base_model = replace(
        control.model,
        attention_normalization=False,
        attention_output_scaling="head_rms_norm",
        attention_head_rms_prescale="max_abs",
        attention_exp_shift="none",
        attention_polynomial_shift="none",
        attention_coefficients="fixed",
        attention_coefficient_sharing="global",
        attention_coefficient_conditioning="static",
        attention_coefficient_parameterization="direct",
        attention_static_sos_parameterization="direct",
        attention_score_transform="identity",
        attention_score_prefactor="none",
        attention_log_hinge="none",
        attention_log_hinge_beta_neg_initial=None,
        attention_log_hinge_beta_pos_initial=None,
        attention_log_hinge_tau_initial=None,
        qk_norm=True,
        qk_norm_type="rms_norm",
        qk_norm_sharing="per_layer",
        qk_norm_initial_scale=None,
        qk_norm_head_scale=True,
        qk_norm_head_scale_initial=1.0,
    )
    if variant == "exp_head_scale_2":
        model = replace(
            base_model,
            attention_backend="fused",
            attention_blocked_implementation="scan",
            attention_degree=None,
            attention_exp_shift="row_max",
            qk_norm_head_scale_initial=2.0,
        )
    elif variant == "fixed_log_hinge_e2s":
        model = replace(
            base_model,
            attention_backend="fused",
            attention_blocked_implementation="scan",
            attention_degree=None,
            attention_log_hinge="fixed",
            attention_log_hinge_beta_neg_initial=1.0,
            attention_log_hinge_beta_pos_initial=2.0,
            attention_log_hinge_tau_initial=0.0,
        )
    elif variant == "positive_taylor_mixture_m8":
        model = replace(
            base_model,
            attention_backend="mosaic",
            attention_blocked_implementation="scan",
            attention_degree=8,
            attention_coefficients="learned",
            attention_coefficient_sharing="per_head",
            attention_coefficient_parameterization="positive_taylor_mixture",
            attention_score_transform="softplus",
            attention_score_prefactor="exp",
        )
    elif variant == "bernstein_cosine_m8":
        model = replace(
            base_model,
            attention_backend="mosaic",
            attention_blocked_implementation="scan",
            attention_degree=8,
            attention_coefficients="learned",
            attention_coefficient_sharing="per_head",
            attention_coefficient_parameterization="bernstein_mixture",
            qk_norm_type="rms_norm_cosine",
            qk_norm_head_scale=False,
        )
    elif variant == "exp_cosine":
        model = replace(
            base_model,
            attention_backend="fused",
            attention_blocked_implementation="scan",
            attention_degree=None,
            attention_exp_shift="row_max",
            qk_norm_type="rms_norm_cosine",
            qk_norm_head_scale=False,
        )
    else:  # hermite_unit_sos_m12
        model = replace(
            base_model,
            attention_backend="mosaic",
            attention_blocked_implementation="scan",
            attention_degree=12,
            attention_coefficients="learned",
            attention_coefficient_sharing="per_head",
            attention_coefficient_parameterization="sum_of_squares",
            attention_static_sos_parameterization="hermite_unit",
        )
    return replace(control, model=model)


def variant_of(config) -> str:
    """Identify which of the six diagnostic variants a config represents."""
    model = config.model
    if model.attention_log_hinge == "fixed":
        return "fixed_log_hinge_e2s"
    if model.attention_coefficient_parameterization == "positive_taylor_mixture":
        return "positive_taylor_mixture_m8"
    if model.attention_coefficient_parameterization == "bernstein_mixture":
        return "bernstein_cosine_m8"
    if model.attention_static_sos_parameterization == "hermite_unit":
        return "hermite_unit_sos_m12"
    if model.qk_norm_type == "rms_norm_cosine":
        return "exp_cosine"
    return "exp_head_scale_2"


def check_recipe(config):
    validate_config(config)
    variant = variant_of(config)
    expected = config_to_dict(recipe(variant))
    actual = config_to_dict(config)
    for entry in (expected, actual):
        for key in EXECUTION_KEYS:
            entry["train"].pop(key, None)
    if actual != expected:
        changed = [
            f"{section}.{name}"
            for section in actual
            for name, value in actual[section].items()
            if value != expected[section].get(name)
        ]
        raise ValueError(f"Recipe differs from {variant}: {changed}")


def check_pilot(config, outcome, validation):
    diagnostic = validation["attention_diagnostics"]
    if not diagnostic.get("valid", False):
        raise RuntimeError(f"Pilot validation diagnostics invalid: {diagnostic.get('issues')}")
    lows = np.asarray([layer["score_min"] for layer in diagnostic["layers"]])
    highs = np.asarray([layer["score_max"] for layer in diagnostic["layers"]])
    if not (np.isfinite(lows).all() and np.isfinite(highs).all()):
        raise RuntimeError("Nonfinite scores in pilot validation")
    if config.model.qk_norm_type == "rms_norm_cosine":
        if not np.all((-COSINE_BOUND <= lows) & (lows <= highs) & (highs <= COSINE_BOUND)):
            raise RuntimeError("Pilot raw scores exceed the unscaled cosine range [-1.01, 1.01]")
    summary = {"variant": variant_of(config), "score_min": float(lows.min()), "score_max": float(highs.max())}
    if config.model.attention_coefficient_parameterization in ("positive_taylor_mixture", "bernstein_mixture"):
        weights = np.asarray(diagnostic["coefficients"]["simplex_weights"])
        if not (np.isfinite(weights).all() and np.allclose(weights.sum(axis=-1), 1.0, atol=1e-5)):
            raise RuntimeError("Invalid simplex weights in pilot validation")
        summary["simplex_min"] = float(weights.min())
        summary["simplex_max"] = float(weights.max())
    return summary


def experiment_spec(config, *, entry_module):
    check_recipe(config)
    shared = attention_spec(config, entry_module=entry_module)
    extra_cpu = ["experiments/transformer_pp/tests/test_static_poly_diagnostics_acceptance.py"]
    if config.model.qk_norm_type == "rms_norm_cosine":
        extra_cpu.append("scaffolds/transformer/tests/test_qk_rms_cosine.py")
    return replace(
        shared,
        check_config=check_recipe,
        check_pilot=check_pilot,
        cpu_tests=tuple(dict.fromkeys((*shared.cpu_tests, *extra_cpu))),
    )


def main(argv=None):
    run_acceptance(partial(experiment_spec, entry_module=__name__), argv)


if __name__ == "__main__":
    main()
