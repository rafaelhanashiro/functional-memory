"""Continuous-input/output Transformer++ reusing the exact scaffold Block and initialization."""

from __future__ import annotations

from dataclasses import replace

from flax import nnx
import jax
import jax.numpy as jnp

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
        last_only: bool = False,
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
        if last_only:
            x = x[:, -1, :]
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
