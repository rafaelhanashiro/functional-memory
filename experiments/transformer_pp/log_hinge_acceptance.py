"""Qualify the static and query-conditioned three-parameter monotone log-hinge runs."""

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
ALLOWED_INITS = ((1.0, 1.0, 0.0), (1.0, 2.0, 0.0))
ALLOWED_LRS = (0.002, 0.001)
EXECUTION_KEYS = (
    "workdir",
    "checkpoint_dir",
    "source_commit",
    "wandb_run_name",
    "wandb_group",
    "wandb_dir",
    "wandb_mode",
)


def recipe(
    mode: str,
    beta_neg: float = 1.0,
    beta_pos: float = 2.0,
    tau: float = 0.0,
    *,
    learning_rate: float = 0.002,
):
    """Derive a log-hinge Transformer++ recipe from the pinned Kennel 2x-LR control."""
    if mode not in ("static", "query"):
        raise ValueError(f"Log-hinge runs require mode 'static' or 'query', got {mode!r}")
    init_tuple = (float(beta_neg), float(beta_pos), float(tau))
    if init_tuple not in ALLOWED_INITS:
        raise ValueError(f"Log-hinge initializations must be in {ALLOWED_INITS}, got {init_tuple}")
    lr = float(learning_rate)
    if lr not in ALLOWED_LRS:
        raise ValueError(f"Log-hinge learning rates must be in {ALLOWED_LRS}, got {lr}")
    path = Path(__file__).parent / "runs" / CONTROL_RUN / "config.yaml"
    if hashlib.sha256(path.read_bytes()).hexdigest() != CONTROL_SHA256:
        raise ValueError(f"Recipe digest changed for control {CONTROL_RUN}")
    control = load_config(path)
    return replace(
        control,
        model=replace(
            control.model,
            attention_backend="fused",
            attention_blocked_implementation="scan",
            attention_degree=None,
            attention_normalization=False,
            attention_output_scaling="head_rms_norm",
            attention_exp_shift="none",
            attention_polynomial_shift="none",
            attention_head_rms_prescale="max_abs",
            attention_coefficients="fixed",
            attention_coefficient_sharing="global",
            attention_coefficient_conditioning="static",
            attention_coefficient_parameterization="direct",
            attention_static_sos_parameterization="direct",
            attention_score_transform="identity",
            attention_score_prefactor="none",
            attention_log_hinge=mode,
            attention_log_hinge_beta_neg_initial=init_tuple[0],
            attention_log_hinge_beta_pos_initial=init_tuple[1],
            attention_log_hinge_tau_initial=init_tuple[2],
        ),
        optim=replace(
            control.optim,
            learning_rate=lr,
            min_learning_rate=lr / 10.0,
        ),
    )


def check_recipe(config):
    validate_config(config)
    model = config.model
    expected = config_to_dict(
        recipe(
            model.attention_log_hinge,
            model.attention_log_hinge_beta_neg_initial,
            model.attention_log_hinge_beta_pos_initial,
            model.attention_log_hinge_tau_initial,
            learning_rate=config.optim.learning_rate,
        )
    )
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
        raise ValueError(f"Recipe differs from the matched log-hinge recipe: {changed}")


def check_pilot(config, outcome, validation):
    diagnostic = validation["attention_diagnostics"]
    if not diagnostic.get("valid", False):
        raise RuntimeError(f"Pilot validation diagnostics invalid: {diagnostic.get('issues')}")
    stats = diagnostic["coefficients"]
    if stats.get("kind") != "log_hinge" or stats.get("mode") != config.model.attention_log_hinge:
        raise RuntimeError(f"Unexpected log-hinge diagnostics header: {stats.get('kind')}, {stats.get('mode')}")
    head_shape = (config.model.num_layers, config.model.num_heads, 3)
    summary = stats["effective_summary"]
    low, high = np.asarray(summary["min"]), np.asarray(summary["max"])
    if low.shape != head_shape or high.shape != head_shape:
        raise RuntimeError(f"Unexpected log-hinge summary shape: {low.shape}, {high.shape}")
    if not (np.isfinite(low).all() and np.isfinite(high).all()):
        raise RuntimeError("Nonfinite log-hinge parameters in pilot validation")
    if np.any(low[..., 0] <= 0.0) or np.any(low[..., 1] <= 0.0):
        raise RuntimeError("Log-hinge slopes must remain strictly positive")
    lows = np.asarray([layer["score_min"] for layer in diagnostic["layers"]])
    highs = np.asarray([layer["score_max"] for layer in diagnostic["layers"]])
    if not (np.isfinite(lows).all() and np.isfinite(highs).all()):
        raise RuntimeError("Nonfinite scores in pilot validation")
    return {
        "beta_neg_range": [float(low[..., 0].min()), float(high[..., 0].max())],
        "beta_pos_range": [float(low[..., 1].min()), float(high[..., 1].max())],
        "tau_range": [float(low[..., 2].min()), float(high[..., 2].max())],
        "score_min": float(lows.min()),
        "score_max": float(highs.max()),
    }


def experiment_spec(config, *, entry_module):
    check_recipe(config)
    shared = attention_spec(config, entry_module=entry_module)
    return replace(
        shared,
        check_config=check_recipe,
        check_pilot=check_pilot,
        cpu_tests=(*shared.cpu_tests, "experiments/transformer_pp/tests/test_log_hinge_acceptance.py"),
    )


def main(argv=None):
    run_acceptance(partial(experiment_spec, entry_module=__name__), argv)


if __name__ == "__main__":
    main()
