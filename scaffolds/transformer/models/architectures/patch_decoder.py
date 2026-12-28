"""Transformer++ for continuous, left-padded patches with per-key validity."""
from __future__ import annotations

from dataclasses import dataclass
import math

from flax import nnx
import jax
import jax.numpy as jnp

from scaffolds.transformer.attention import bea, qk_norm
from scaffolds.transformer.attention.output_scaling import scale_attention_output
from scaffolds.transformer.attention.positional import apply_rope
from scaffolds.transformer.models.architectures.transformer import SwiGLU
from scaffolds.transformer.models.components.normalization import RMSNorm
from scaffolds.transformer.models.initialization import apply_initialization

BASELINES = ("softmax", "exp_hrms")
VARIANTS = bea.MECHANISMS


@dataclass(frozen=True)
class Decoder:
    mechanism: str
    layers: int = 20
    width: int = 640
    heads: int = 10
    patch: int = 8
    horizon: int = 128
    dtype: str = "bfloat16"
    remat: bool = True
    require_fused: bool = False
    dot_precision: str = "split"

    def __post_init__(self):
        if self.mechanism not in VARIANTS or self.dtype not in ("bfloat16", "float32"):
            raise ValueError("Unsupported attention or precision")
        if min(self.layers, self.width, self.heads, self.patch, self.horizon) < 1 or self.width % (2*self.heads):
            raise ValueError("Expected positive dimensions and even head width")

    @property
    def scale(self):
        return 1.0 if self.mechanism in BASELINES else 1/6


class MaskedAttention(nnx.Module):
    def __init__(self, cfg, rngs):
        self.cfg = cfg
        width, heads = cfg.width, cfg.heads
        dim = width // heads
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self, name, nnx.Linear(width, width, use_bias=False, rngs=rngs))
        self.q_gain = nnx.Param(jnp.ones(dim))
        self.k_gain = nnx.Param(jnp.ones(dim))
        self.gamma = nnx.Param(jnp.full((heads, 1), math.log(cfg.scale)))
        if cfg.mechanism == "exp_hrms":
            self.gain = nnx.Param(jnp.ones((heads, dim)))
        if cfg.mechanism not in BASELINES:
            self.kernel = nnx.Param(jnp.zeros((width, heads, 2)))
            self.bias = nnx.Param(jnp.tile(jnp.array([1., 0.]), (heads, 1)))
            if cfg.mechanism.endswith("_geom"):
                self.theta = nnx.Param(jnp.zeros((heads, 2)))

    def __call__(self, x, valid):
        cfg = self.cfg
        shape = (*x.shape[:2], cfg.heads, cfg.width // cfg.heads)
        q, k, v = (proj(x).reshape(shape) for proj in (self.q_proj, self.k_proj, self.v_proj))
        q, k = qk_norm.rms_score_operands(q.astype(jnp.float32), k.astype(jnp.float32),
                                           self.q_gain[...], self.k_gain[...], eps=1e-6)
        q = qk_norm.scale_rms_queries(q, self.gamma[...])
        pos = jnp.arange(x.shape[1])
        q, k = (apply_rope(a, pos, 10_000.).astype(v.dtype) for a in (q, k))
        coeff = theta = None
        if cfg.mechanism not in BASELINES:
            coeff = self.bias[...] + jnp.einsum("btd,dhr->bthr", x, self.kernel[...]) / math.sqrt(cfg.width)
            if cfg.mechanism.endswith("_geom"):
                theta = self.theta[...]
        y = bea.attend(q, k, v, valid, cfg.mechanism, coefficients=coeff, theta=theta,
                       require_fused=cfg.require_fused, precision=cfg.dot_precision)
        if cfg.mechanism == "exp_hrms":
            y = scale_attention_output(y.astype(jnp.float32), "head_rms_norm",
                                       output_norm_scale=self.gain[...], head_rms_prescale="max_abs")
        return self.o_proj(y.reshape(x.shape))


class PatchBlock(nnx.Module):
    def __init__(self, cfg, rngs):
        self.attention_norm = RMSNorm(cfg.width, fp32=True)
        self.attention = MaskedAttention(cfg, rngs)
        self.ffn_norm = RMSNorm(cfg.width, fp32=True)
        self.feed_forward = SwiGLU(cfg.width, 3 * cfg.width, rngs=rngs)

    def __call__(self, x, valid):
        x = x + self.attention(self.attention_norm(x), valid)
        return x + self.feed_forward(self.ffn_norm(x))


class PatchDecoder(nnx.Module):
    """Stack layer parameters once and scan the blocks, optionally rematerializing."""
    def __init__(self, cfg: Decoder, seed: int):
        self.cfg = cfg
        rngs = nnx.Rngs(params=seed)
        self.input_proj = nnx.Linear(3 * cfg.patch, cfg.width, rngs=rngs)
        self.blocks = nnx.List([PatchBlock(cfg, rngs) for _ in range(cfg.layers)])
        self.final_norm = RMSNorm(cfg.width, fp32=True)
        self.output_proj = nnx.Linear(cfg.width, cfg.horizon * 10, rngs=rngs)
        apply_initialization(self, "transformer_reference", rngs.params(), num_layers=cfg.layers)
        for _, module in nnx.iter_graph(self):
            if isinstance(module, nnx.Linear):
                module.dtype = jnp.dtype(cfg.dtype)
        graphs, states = zip(*(nnx.split(block) for block in self.blocks))
        self.layers = nnx.merge(graphs[0], jax.tree.map(lambda *xs: jnp.stack(xs), *states))
        del self.blocks

    def __call__(self, features, valid, *, last_only=False):
        x = self.input_proj(features).astype(jnp.float32)
        graph, layers = nnx.split(self.layers)

        def block(h, params):
            return nnx.merge(graph, params)(h, valid), None

        fn = jax.checkpoint(block, prevent_cse=False) if self.cfg.remat else block
        x, _ = jax.lax.scan(fn, x, layers)
        if last_only:
            x = x[:, -1]
        out = self.output_proj(self.final_norm(x)).astype(jnp.float32)
        return out.reshape(*out.shape[:-1], self.cfg.horizon, 10)
