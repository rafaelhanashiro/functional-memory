"""Qualify the 2x-LR QK head-scale temperature-sweep runs at key width 64."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
import hashlib
import math
from pathlib import Path

import numpy as np

from scaffolds.transformer.acceptance import attention_spec, main as run_acceptance
from scaffolds.transformer.configs import config_to_dict, load_config
from scaffolds.transformer.configs.base import validate_config

CONTROL_RUN = "r5373bdd75d07"
CONTROL_SHA256 = "2f9af45c2f64ddf04a4a521d7fde92904f507566733c0772b3a3a533f10a6cec"
ALLOWED_VARIANTS = (
    # Priority 1: SoS poly temperature sweep (m = 8, Mosaic on B200)
    "query_sos_sp_pref_sp_in_hs2",
    "query_sos_exp_pref_sp_in_hs1p5",
    "query_sos_exp_pref_sp_in_hs2",
    "static_sos_exp_pref_sp_in_hs1p5",
    "query_sos_sp_in_hs2",
    "query_sos_sp_pref_raw_in_hs2",
    "query_sos_exp_pref_raw_in_hs1p5",
    # Priority 2: exp temperature sweep & query-dependent temperature (fused on B300/B200)
    "exp_hs3",
    "exp_hs4",
    "exp_token_scale_hs2",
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


def _control_config():
    path = Path(__file__).parent / "runs" / CONTROL_RUN / "config.yaml"
    if hashlib.sha256(path.read_bytes()).hexdigest() != CONTROL_SHA256:
        raise ValueError(f"Recipe digest changed for control {CONTROL_RUN}")
    return load_config(path)


def recipe(variant: str):
    """Derive one of the ten 2x-LR temperature-sweep recipes from the pinned Kennel control."""
    if variant not in ALLOWED_VARIANTS:
        raise ValueError(f"Unknown temperature-sweep variant {variant!r}; expected one of {ALLOWED_VARIANTS}")
    control = _control_config()
    base_model = replace(
        control.model,
        attention_normalization=False,
        attention_output_scaling="head_rms_norm",
        attention_head_rms_prescale="max_abs",
        attention_exp_shift="none",
        attention_polynomial_shift="none",
        attention_negative_score_branch="none",
        qk_norm=True,
        qk_norm_type="rms_norm",
        qk_norm_sharing="per_layer",
        qk_norm_initial_scale=None,
        qk_norm_head_scale=True,
        qk_norm_head_scale_initial=1.0,
        qk_norm_token_scale="none",
        qk_norm_token_scale_kernel_weight_decay=False,
    )
    query_sos = replace(
        base_model,
        attention_backend="mosaic",
        attention_blocked_implementation="scan",
        attention_degree=8,
        attention_coefficients="learned",
        attention_coefficient_sharing="per_head",
        attention_coefficient_conditioning="query",
        attention_coefficient_activation="tanh",
        attention_coefficient_parameterization="sum_of_squares",
        attention_coefficient_amplitude_initial=0.0,
        attention_coefficient_projection_initial_std=1.0 / math.sqrt(control.model.hidden_size),
        attention_coefficient_kernel_weight_decay=True,
        attention_coefficient_input_power=0,
        attention_static_sos_parameterization="direct",
    )
    plain_exp = replace(
        base_model,
        attention_backend="fused",
        attention_blocked_implementation="scan",
        attention_degree=None,
        attention_exp_shift="row_max",
        attention_coefficients="fixed",
        attention_coefficient_sharing="global",
        attention_coefficient_conditioning="static",
        attention_coefficient_activation="identity",
        attention_coefficient_parameterization="direct",
        attention_coefficient_amplitude_initial=1.0,
        attention_coefficient_projection_initial_std=0.0,
        attention_coefficient_kernel_weight_decay=False,
        attention_coefficient_input_power=0,
        attention_static_sos_parameterization="direct",
        attention_score_transform="identity",
        attention_score_prefactor="none",
    )

    if variant == "query_sos_sp_pref_sp_in_hs2":
        model = replace(
            query_sos,
            attention_degree=9,
            attention_coefficient_input_power=1,
            attention_score_transform="softplus",
            attention_score_prefactor="none",
            qk_norm_head_scale_initial=2.0,
        )
    elif variant == "query_sos_exp_pref_sp_in_hs1p5":
        model = replace(
            query_sos,
            attention_score_transform="softplus",
            attention_score_prefactor="exp",
            qk_norm_head_scale_initial=1.5,
        )
    elif variant == "query_sos_exp_pref_sp_in_hs2":
        model = replace(
            query_sos,
            attention_score_transform="softplus",
            attention_score_prefactor="exp",
            qk_norm_head_scale_initial=2.0,
        )
    elif variant == "static_sos_exp_pref_sp_in_hs1p5":
        model = replace(
            base_model,
            attention_backend="mosaic",
            attention_blocked_implementation="scan",
            attention_degree=8,
            attention_coefficients="learned",
            attention_coefficient_sharing="per_head",
            attention_coefficient_conditioning="static",
            attention_coefficient_activation="identity",
            attention_coefficient_parameterization="sum_of_squares",
            attention_coefficient_amplitude_initial=1.0,
            attention_coefficient_projection_initial_std=0.0,
            attention_coefficient_kernel_weight_decay=False,
            attention_coefficient_input_power=0,
            attention_static_sos_parameterization="relative_taylor",
            attention_score_transform="softplus",
            attention_score_prefactor="exp",
            qk_norm_head_scale_initial=1.5,
        )
    elif variant == "query_sos_sp_in_hs2":
        model = replace(
            query_sos,
            attention_score_transform="softplus",
            attention_score_prefactor="none",
            qk_norm_head_scale_initial=2.0,
        )
    elif variant == "query_sos_sp_pref_raw_in_hs2":
        model = replace(
            query_sos,
            attention_score_transform="identity",
            attention_score_prefactor="softplus",
            qk_norm_head_scale_initial=2.0,
        )
    elif variant == "query_sos_exp_pref_raw_in_hs1p5":
        model = replace(
            query_sos,
            attention_score_transform="identity",
            attention_score_prefactor="exp",
            qk_norm_head_scale_initial=1.5,
        )
    elif variant == "exp_hs3":
        model = replace(plain_exp, qk_norm_head_scale_initial=3.0)
    elif variant == "exp_hs4":
        model = replace(plain_exp, qk_norm_head_scale_initial=4.0)
    else:  # exp_token_scale_hs2
        model = replace(
            plain_exp,
            qk_norm_head_scale_initial=2.0,
            qk_norm_token_scale="cosine",
            qk_norm_token_scale_kernel_weight_decay=True,
        )
    return replace(control, model=model)


def variant_of(config) -> str:
    """Identify which of the ten temperature-sweep variants a config represents."""
    model = config.model
    hs = float(getattr(model, "qk_norm_head_scale_initial", 1.0))
    if model.attention_degree is None:
        if getattr(model, "qk_norm_token_scale", "none") == "cosine":
            return "exp_token_scale_hs2"
        if math.isclose(hs, 3.0):
            return "exp_hs3"
        if math.isclose(hs, 4.0):
            return "exp_hs4"
        raise ValueError(f"Unexpected exp head_scale_initial={hs}")
    if model.attention_coefficient_conditioning == "static":
        return "static_sos_exp_pref_sp_in_hs1p5"
    if model.attention_score_transform == "softplus":
        if model.attention_score_prefactor == "exp":
            if math.isclose(hs, 1.5):
                return "query_sos_exp_pref_sp_in_hs1p5"
            if math.isclose(hs, 2.0):
                return "query_sos_exp_pref_sp_in_hs2"
            raise ValueError(f"Unexpected query e^s h(sp(s)) head_scale_initial={hs}")
        if model.attention_coefficient_input_power == 1:
            return "query_sos_sp_pref_sp_in_hs2"
        return "query_sos_sp_in_hs2"
    if model.attention_score_prefactor == "softplus":
        return "query_sos_sp_pref_raw_in_hs2"
    if model.attention_score_prefactor == "exp":
        return "query_sos_exp_pref_raw_in_hs1p5"
    raise ValueError(f"Unrecognized temperature-sweep recipe: transform={model.attention_score_transform!r}, "
                     f"prefactor={model.attention_score_prefactor!r}")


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
    return {
        "variant": variant_of(config),
        "head_scale_initial": float(config.model.qk_norm_head_scale_initial),
        "score_min": float(lows.min()),
        "score_max": float(highs.max()),
    }


def experiment_spec(config, *, entry_module):
    check_recipe(config)
    shared = attention_spec(config, entry_module=entry_module)
    extra_cpu = ("experiments/transformer_pp/tests/test_temperature_sweep_acceptance.py",)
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
