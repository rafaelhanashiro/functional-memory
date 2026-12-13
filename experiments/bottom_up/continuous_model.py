"""Attention diagnostics for continuous LDS and in-context regression tasks."""

from __future__ import annotations

from flax import nnx
import jax
import numpy as np

from scaffolds.transformer.configs import ModelConfig
from scaffolds.transformer.models.architectures.continuous import (
    ContinuousTransformer,
    build_continuous_model,
    create_continuous_state,
    parameter_count,
)


def extract_attention_summary(
    graphdef,
    params,
    config: ModelConfig,
    sample_inputs: jax.Array,
    sample_mask: jax.Array,
    *,
    subtask_ids: jax.Array | None = None,
    subtask_names: tuple[str, ...] = (),
) -> dict:
    """Summarize learned QK head scales and static/query effective polynomial coefficients."""
    model = nnx.merge(graphdef, params)
    summary: dict = {}
    if hasattr(model, "qk_norm_head_log_scale"):
        scales = np.exp(np.asarray(model.qk_norm_head_log_scale[...], dtype=np.float64))
        summary["qk_norm_head_scales"] = scales.tolist()

    is_poly = (
        config.attention_degree is not None
        and config.attention_degree >= 1
        and config.attention_coefficients == "learned"
        and not config.attention_normalization
        and config.attention_coefficient_conditioning in ("static", "query")
    )
    if not is_poly:
        return summary

    _, coeffs = model(sample_inputs, deterministic=True, return_coefficients=True)
    # coeffs shape: [L, B, T, H, m+1]
    c = np.asarray(coeffs, dtype=np.float64)
    valid = np.asarray(sample_mask, dtype=np.float64) > 0.5  # [B, T]
    # Select valid positions: shape [L, N_valid, H, m+1]
    c_valid = c[:, valid, :, :]
    mean_c = c_valid.mean(axis=1)  # [L, H, m+1]
    std_c = c_valid.std(axis=1)    # [L, H, m+1]
    max_abs = np.maximum(np.max(np.abs(mean_c), axis=-1, keepdims=True), 1e-12)
    summary["coefficients_mean"] = mean_c.tolist()
    summary["coefficients_mean_normalized"] = (mean_c / max_abs).tolist()
    if config.attention_coefficient_conditioning == "query":
        summary["coefficients_std"] = std_c.tolist()
        if subtask_ids is not None and subtask_names:
            sub = np.asarray(subtask_ids, dtype=np.int32)
            by_sub = {}
            for idx, name in enumerate(subtask_names):
                sel = valid & (sub[:, None] == idx)
                if np.any(sel):
                    sub_mean = c[:, sel, :, :].mean(axis=1)
                    by_sub[name] = sub_mean.tolist()
            summary["coefficients_mean_by_subtask"] = by_sub
    return summary
