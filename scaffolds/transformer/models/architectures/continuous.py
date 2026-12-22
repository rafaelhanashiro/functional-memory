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

    def enable_horizon(self, variant: str, days: int, embedding_std: float, seed: int):
        """Keep the original query-independent output slices even in the base controls."""
        cfg = self.config
        allowed = ()
        if cfg.attention_b1 == "full":
            allowed = ("b1_base", "b1_query", "b1_coeff")
        elif cfg.attention_b1 == "none" and cfg.attention_degree is None:
            allowed = (("softmax_base", "softmax_query", "softmax_temp") if cfg.attention_normalization
                       else ("exp_base", "exp_query", "exp_temp"))
        elif cfg.attention_b1 == "none" and not cfg.attention_normalization:
            if cfg.attention_coefficient_conditioning == "query":
                allowed = ("poly_base", "poly_query", "poly_coeff")
            elif cfg.attention_degree == 1 and cfg.attention_fixed_coefficients == (0., 1.):
                allowed = ("linear_query",)
        if (variant not in allowed or days <= 0 or self.output_dim % days or cfg.dropout or
                cfg.attention_mechanism != "dot_product"):
            raise ValueError("Invalid forecast conditioning")
        if variant.endswith("_base"):
            return
        self.horizon_variant = variant
        width = self.config.hidden_size
        # Separate RNG stream keeps common parameters identical across paired arms.
        key = jax.random.fold_in(jax.random.PRNGKey(seed), 0xDA7)
        self.day_embedding = nnx.Param(embedding_std * jax.random.normal(key, (days, width)))
        self.day_embedding.set_metadata(weight_decay=False)
        if variant.endswith("_temp"):
            shape = (width, self.config.num_heads)
            direction = jax.random.normal(jax.random.fold_in(key, 1), shape) / width**0.5
            self.temperature_kernel = nnx.Param(direction)
            self.temperature_amplitude = nnx.Param(jnp.zeros(self.config.num_heads))
            self.temperature_amplitude.set_metadata(weight_decay=False)

    def _forecast_days(self, layer, x, parameters, last_only):
        """One shared final block with a query per day and the same output columns as the controls."""
        offsets = self.day_embedding[...]
        days = len(offsets)
        temperature = None
        if self.horizon_variant.endswith("_temp"):
            temperature = self.temperature_kernel[...], self.temperature_amplitude[...]
        def read(offset, inputs=x):
            y = layer(inputs, attention_parameters=parameters, query_offset=offset,
                      condition_coefficients=self.horizon_variant.endswith("_coeff"), temperature=temperature)
            return self.final_norm(y[:, -1] if last_only else y)

        # [batch, (time), day, hidden]. No features pass between different forecast days.
        if self.horizon_variant.startswith("b1_"):
            # Triton custom calls take an explicit batch axis. Keep the 4 days
            # independent within it so no vmap rule or cross-day mask is needed.
            batch, time, hidden = x.shape
            inputs = jnp.broadcast_to(x, (days, *x.shape)).reshape(days * batch, time, hidden)
            offset = jnp.repeat(offsets, batch, axis=0)[:, None, :]
            z = read(offset, inputs)
            states = jnp.moveaxis(z.reshape(days, batch, *z.shape[1:]), 0, -2)
        else:
            states = jax.vmap(read, out_axes=-2)(offsets)
        kernels = self.output_proj.kernel[...].reshape(self.config.hidden_size, days, -1)
        forecast = jnp.einsum("...dh,hdp->...dp", states, kernels)
        return forecast.reshape(*states.shape[:-2], self.output_dim) + self.output_proj.bias[...]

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
            if index == len(self.layer_names) - 1 and hasattr(self, "horizon_variant"):
                if return_coefficients:
                    raise ValueError("The day-conditioned final layer has a separate coefficient axis")
                return self._forecast_days(layer, x, parameters, last_only)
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
    settings = config.data.dataset_config
    if isinstance(settings, dict) and "horizon_variant" in settings:
        model.enable_horizon(settings["horizon_variant"], settings["forecast_days"],
                             settings["day_embedding_std"], config.train.seed)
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
