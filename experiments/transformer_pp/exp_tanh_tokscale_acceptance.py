"""Qualify unnormalized exp @ head_scale_initial=2.0 with tanh query-dependent temperature (2x LR, d_K = 64)."""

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


def recipe():
    """Derive exp @ head_scale_initial=2.0 + tanh token scale from the pinned Kennel 2x-LR control."""
    control = _control_config()
    model = replace(
        control.model,
        attention_backend="fused",
        attention_blocked_implementation="scan",
        attention_normalization=False,
        attention_output_scaling="head_rms_norm",
        attention_head_rms_prescale="max_abs",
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
        attention_polynomial_shift="none",
        attention_negative_score_branch="none",
        qk_norm=True,
        qk_norm_type="rms_norm",
        qk_norm_sharing="per_layer",
        qk_norm_initial_scale=None,
        qk_norm_head_scale=True,
        qk_norm_head_scale_initial=2.0,
        qk_norm_token_scale="tanh",
        qk_norm_token_scale_kernel_weight_decay=True,
    )
    return replace(control, model=model)


def check_recipe(config):
    validate_config(config)
    expected = config_to_dict(recipe())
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
        raise ValueError(f"Recipe differs from exp_tanh_tokscale_hs2: {changed}")


def check_pilot(config, outcome, validation):
    diagnostic = validation["attention_diagnostics"]
    if not diagnostic.get("valid", False):
        raise RuntimeError(f"Pilot validation diagnostics invalid: {diagnostic.get('issues')}")
    lows = np.asarray([layer["score_min"] for layer in diagnostic["layers"]])
    highs = np.asarray([layer["score_max"] for layer in diagnostic["layers"]])
    if not (np.isfinite(lows).all() and np.isfinite(highs).all()):
        raise RuntimeError("Nonfinite scores in pilot validation")
    ts = diagnostic.get("qk_norm_token_scales")
    if not ts or not ts.get("finite", False):
        raise RuntimeError("Missing or nonfinite qk_norm_token_scales report in pilot validation")
    return {
        "variant": "exp_tanh_tokscale_hs2",
        "head_scale_initial": float(config.model.qk_norm_head_scale_initial),
        "token_scale_mode": config.model.qk_norm_token_scale,
        "score_min": float(lows.min()),
        "score_max": float(highs.max()),
    }


def experiment_spec(config, *, entry_module):
    check_recipe(config)
    shared = attention_spec(config, entry_module=entry_module)
    extra_cpu = ("experiments/transformer_pp/tests/test_exp_tanh_tokscale_acceptance.py",)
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
