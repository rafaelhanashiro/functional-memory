"""Continuous-input/output Transformer++ reusing the exact scaffold Block and initialization."""

from __future__ import annotations

from dataclasses import replace

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from scaffolds.transformer.attention.parameters import (
    attention_parameter_specs,
    initialize_attention_parameters,
    mechanism_key,
    parameters_for_layer,
)
from scaffolds.transformer.configs import Config, ModelConfig
from scaffolds.transformer.models.architectures.transformer import Block
from scaffolds.transformer.models.components.normalization import RMSNorm
from scaffolds.transformer.models.initialization import apply_initialization
from scaffolds.transformer.training.optim import make_optimizer
from scaffolds.transformer.training.state import TrainState


class ContinuousTransformer(nnx.Module):
    """Transformer++ blocks with linear continuous input/output projections."""

    def __init__(self, config: ModelConfig, *, input_dim: int, output_dim: int, rngs: nnx.Rngs):
        config.__post_init__()
        if config.attention_backend == "auto":
            from scaffolds.transformer.attention.backends.selection import resolve_attention_backend

            config = replace(config, attention_backend=resolve_attention_backend(config))
        self.config = config
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.input_proj = nnx.Linear(input_dim, config.hidden_size, use_bias=True, rngs=rngs)
        self.dropout = nnx.Dropout(config.dropout)
        self.layer_names = tuple(f"layers_{idx}" for idx in range(config.num_layers))
        for layer_name in self.layer_names:
            setattr(self, layer_name, Block(config, rngs=rngs))
        self.final_norm = RMSNorm(config.hidden_size, config.rms_norm_eps, fp32=config.rms_norm_fp32)
        self.output_proj = nnx.Linear(config.hidden_size, output_dim, use_bias=True, rngs=rngs)
        self.attention_parameter_specs = attention_parameter_specs(config)
        random_mechanism = any(spec.initial_std or spec.initializer for spec in self.attention_parameter_specs)
        initialize_attention_parameters(
            self,
            self.attention_parameter_specs,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            key=mechanism_key(rngs.params.key[...]) if random_mechanism else None,
        )
        if config.initialization != "flax_default":
            apply_initialization(self, config.initialization, rngs.params(), num_layers=config.num_layers)

    def __call__(
        self,
        inputs: jax.Array,
        *,
        deterministic: bool = True,
        rngs: nnx.Rngs | jax.Array | None = None,
        return_coefficients: bool = False,
    ):
        cfg = self.config
        if inputs.shape[1] > cfg.max_seq_len:
            raise ValueError(f"Sequence length {inputs.shape[1]} exceeds max_seq_len={cfg.max_seq_len}")
        x = self.input_proj(inputs)
        x = self.dropout(x, deterministic=deterministic, rngs=rngs)
        captured = []
        for index, layer_name in enumerate(self.layer_names):
            layer = getattr(self, layer_name)
            parameters = parameters_for_layer(self, self.attention_parameter_specs, index)
            if return_coefficients:
                x, layer_coeffs = layer(
                    x,
                    deterministic=deterministic,
                    rngs=rngs,
                    attention_parameters=parameters,
                    return_coefficients=True,
                    coefficient_score_transform=cfg.attention_score_transform,
                )
                captured.append(layer_coeffs)
            else:
                x = layer(x, deterministic=deterministic, rngs=rngs, attention_parameters=parameters)
        x = self.final_norm(x)
        preds = self.output_proj(x)
        if return_coefficients:
            return preds, jnp.stack(captured)  # [L, B, T, H, m+1]
        return preds


def build_continuous_model(config: ModelConfig, *, input_dim: int, output_dim: int, seed: int) -> ContinuousTransformer:
    rng = jax.random.PRNGKey(seed)
    return ContinuousTransformer(
        config,
        input_dim=input_dim,
        output_dim=output_dim,
        rngs=nnx.Rngs(params=rng, dropout=jax.random.fold_in(rng, 0)),
    )


def create_continuous_state(config: Config, *, input_dim: int, output_dim: int) -> TrainState:
    model = build_continuous_model(config.model, input_dim=input_dim, output_dim=output_dim, seed=config.train.seed)
    dtype = {"bfloat16": jnp.bfloat16, "float32": jnp.float32}[config.train.dtype]
    for _, module in nnx.iter_graph(model):
        if isinstance(module, nnx.Module) and hasattr(module, "dtype"):
            module.dtype = dtype
    graphdef, params = nnx.split(model, nnx.Param)
    if any(leaf.dtype != jnp.float32 for leaf in jax.tree_util.tree_leaves(params)):
        raise ValueError("All trainable parameters must initialize in FP32")
    return TrainState.create(graphdef, params=params, tx=make_optimizer(config))


def parameter_count(params) -> int:
    return int(sum(arr.size for arr in jax.tree_util.tree_leaves(params)))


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
