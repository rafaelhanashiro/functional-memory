"""Sample next-token streams from six seeded, frozen Transformer teachers."""
import argparse
import os
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from scaffolds.transformer.attention.output_scaling import scale_attention_output
from scaffolds.transformer.attention.parameters import parameters_for_layer
from scaffolds.transformer.attention.positional import apply_rope
from scaffolds.transformer.attention.qk_norm import rms_score_operands, scale_rms_queries
from scaffolds.transformer.attention.unnormalized import _learned_polynomial
from scaffolds.transformer.configs import ModelConfig
from scaffolds.transformer.data.corpora.fineweb_12b.ofm.data.packed import ResumablePackedSequenceWriter
from scaffolds.transformer.data.packed import load_packed_manifest
from scaffolds.transformer.models import build_model
from scaffolds.transformer.training.checkpointing import state_sha256

CONTEXT = 64
VOCAB = 128
BATCH = 128
SPLITS = {"train": 65536, "eval": 512, "test": 512}
DEFAULT_ARCHITECTURE = dict(
    num_layers=3, degree=4, hidden_size=128, num_heads=4,
    qk_head_dim=32, value_head_dim=32, intermediate_size=384, vocab_size=VOCAB,
)


def _architecture_metadata(*, num_layers=3, degree=4, hidden_size=128, num_heads=4,
                           qk_head_dim=32, value_head_dim=32, intermediate_size=384, vocab_size=VOCAB):
    arch = dict(
        num_layers=num_layers, degree=degree, hidden_size=hidden_size, num_heads=num_heads,
        qk_head_dim=qk_head_dim, value_head_dim=value_head_dim, intermediate_size=intermediate_size,
        vocab_size=vocab_size,
    )
    if arch == DEFAULT_ARCHITECTURE:
        return None
    if all(arch[k] == DEFAULT_ARCHITECTURE[k] for k in arch if k not in ("num_layers", "degree")):
        return dict(num_layers=num_layers, degree=degree)
    return arch


def shape(family, *, num_layers=3, degree=4, hidden_size=128, num_heads=4,
          qk_head_dim=32, value_head_dim=32, intermediate_size=384, vocab_size=VOCAB):
    if family not in ("poly", "exp"):
        raise ValueError(family)
    return ModelConfig(vocab_size=vocab_size, max_seq_len=CONTEXT, num_layers=num_layers, hidden_size=hidden_size,
                       num_heads=num_heads, num_kv_heads=num_heads, qk_head_dim=qk_head_dim,
                       value_head_dim=value_head_dim, intermediate_size=intermediate_size,
                       attention_backend="blocked", attention_blocked_implementation="strips",
                       attention_degree=degree if family == "poly" else None, attention_normalization=False,
                       attention_output_scaling="head_rms_norm", attention_head_rms_prescale="max_abs",
                       attention_exp_shift="row_max" if family == "exp" else "none",
                       attention_coefficients="learned" if family == "poly" else "fixed",
                       attention_coefficient_sharing="per_head" if family == "poly" else "global",
                       attention_coefficient_parameterization="direct", attention_coefficient_conditioning="static",
                       qk_norm=True, qk_norm_type="rms_norm", qk_norm_sharing="per_layer",
                       qk_norm_initial_scale=None, qk_norm_head_scale=True, initialization="transformer_reference")


def teacher(family, seed, *, num_layers=3, degree=4, hidden_size=128, num_heads=4,
            qk_head_dim=32, value_head_dim=32, intermediate_size=384, vocab_size=VOCAB,
            fixed_coefficients=None):
    # Construct all common weights on the CPU to give each paired teacher the identical backbone.
    arch_kwargs = dict(
        num_layers=num_layers, degree=degree, hidden_size=hidden_size, num_heads=num_heads,
        qk_head_dim=qk_head_dim, value_head_dim=value_head_dim, intermediate_size=intermediate_size,
        vocab_size=vocab_size,
    )
    with jax.default_device(jax.devices("cpu")[0]):
        cfg = shape(family, **arch_kwargs)
        model = build_model(cfg, jax.random.PRNGKey(seed))
        coefficients = None
        if family == "poly":
            if fixed_coefficients is not None:
                fixed = np.asarray(fixed_coefficients, dtype=np.float32)
                if fixed.shape != (cfg.attention_degree + 1,):
                    raise ValueError(f"Expected {cfg.attention_degree + 1} fixed coefficients, got {fixed.shape}")
                coefficients = np.broadcast_to(fixed, (cfg.num_layers, cfg.num_heads, cfg.attention_degree + 1)).copy()
            else:
                rng = np.random.default_rng(np.random.SeedSequence([2391, seed]))
                coefficients = rng.uniform(-1, 1, (cfg.num_layers, cfg.num_heads, cfg.attention_degree + 1)).astype(np.float32)
            model.polynomial_coefficients[...] = jnp.asarray(coefficients)
        graph, params = nnx.split(model, nnx.Param)
        backbone = nnx.from_flat_state([(k,v) for k,v in nnx.to_flat_state(params)
                                       if k != ("polynomial_coefficients",)])
        identity = dict(family=family, seed=seed, backbone_sha256=state_sha256(backbone),
                        parameters_sha256=state_sha256(params),
                        coefficients=coefficients.tolist() if coefficients is not None else None)
    arch_meta = _architecture_metadata(**arch_kwargs)
    if arch_meta is not None:
        identity["architecture"] = arch_meta
    if family == "poly" and fixed_coefficients is not None:
        identity["fixed_coefficients"] = [float(x) for x in fixed_coefficients]
    return graph, jax.device_put(params, jax.devices()[0]), identity


def decoder(graph, family, temperature=1):
    """Cache K/V for one-token sampling. Each build verifies every position against the shared full forward."""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")

    @jax.jit
    def generate(params, start, uniforms):
        model = nnx.merge(graph, params)
        cfg = model.config
        qk_dim, v_dim, heads = cfg.qk_head_dim, cfg.value_head_dim, cfg.num_heads
        batch = start.shape[0]
        k_cache = jnp.zeros((cfg.num_layers, batch, CONTEXT, heads, qk_dim), dtype=jnp.float32)
        v_cache = jnp.zeros((cfg.num_layers, batch, CONTEXT, heads, v_dim), dtype=jnp.float32)

        def step(carry, inputs):
            keys, vals, token = carry
            index, uniform = inputs
            x = model.token_embedding(token[:, None])
            for layer, name in enumerate(model.layer_names):
                block = getattr(model, name)
                att = block.attention
                p = parameters_for_layer(model, model.attention_parameter_specs, layer)
                hidden = block.attention_norm(x)
                q = att.q_proj(hidden).reshape(batch, 1, heads, qk_dim)
                k = att.k_proj(hidden).reshape(batch, 1, heads, qk_dim)
                v = att.v_proj(hidden).reshape(batch, 1, heads, v_dim)
                q, k = rms_score_operands(q, k, p["qk_norm_q_gain"], p["qk_norm_k_gain"], eps=cfg.qk_norm_eps)
                q = apply_rope(scale_rms_queries(q, p["qk_norm_head_log_scale"]), index[None])
                k = apply_rope(k, index[None])
                keys = keys.at[layer, :, index].set(k[:, 0])
                vals = vals.at[layer, :, index].set(v[:, 0])
                scores = jnp.einsum("bqhd,bkhd->bhqk", q, keys[layer]) * qk_dim**-.5
                mask = jnp.arange(CONTEXT) <= index
                shift = None
                if family == "exp":
                    masked = jnp.where(mask, scores, -jnp.inf)
                    maximum = masked.max(axis=-1, keepdims=True)
                    weights = jnp.exp(masked - maximum)
                    shift = maximum[..., 0].transpose(0, 2, 1)
                else:
                    weights = jnp.where(mask, _learned_polynomial(scores, p["polynomial_coefficients"]), 0.)
                y = jnp.einsum("bhqk,bkhd->bqhd", weights, vals[layer])
                y = scale_attention_output(y, "head_rms_norm", output_norm_scale=p["output_norm_scale"],
                                           eps=cfg.rms_norm_eps, output_shift=shift, head_rms_prescale="max_abs")
                x = x + att.o_proj(y.reshape(batch, 1, cfg.hidden_size))
                x = x + block.feed_forward(block.ffn_norm(x))
            logits = model.lm_head(model.final_norm(x))[:, 0]
            cdf = jnp.cumsum(jax.nn.softmax(logits / temperature), axis=-1)
            token = jnp.minimum((uniform[:, None] >= cdf).sum(axis=-1), cfg.vocab_size - 1).astype(jnp.int32)
            return (keys, vals, token), (token, logits)
        _, (samples, logits) = jax.lax.scan(step, (k_cache, v_cache, start), (jnp.arange(CONTEXT), uniforms))
        return jnp.concatenate([start[:, None], samples.T], axis=1), logits.transpose(1,0,2)
    return generate


def build(destination, family, seed, *, splits=None, stream_offset=0, temperature=1,
          num_layers=3, degree=4, hidden_size=128, num_heads=4, qk_head_dim=32,
          value_head_dim=32, intermediate_size=384, vocab_size=VOCAB, fixed_coefficients=None):
    splits = SPLITS if splits is None else splits
    architecture = dict(
        num_layers=num_layers, degree=degree, hidden_size=hidden_size, num_heads=num_heads,
        qk_head_dim=qk_head_dim, value_head_dim=value_head_dim, intermediate_size=intermediate_size,
        vocab_size=vocab_size,
    )
    graph, params, identity = teacher(family, seed, **architecture, fixed_coefficients=fixed_coefficients)
    _, _, paired = teacher("exp" if family == "poly" else "poly", seed, **architecture)
    if identity["backbone_sha256"] != paired["backbone_sha256"]:
        raise ValueError("Paired teachers have different non-kernel parameters")
    generate = decoder(graph, family, temperature)
    full = jax.jit(lambda p, x: nnx.merge(graph, p)(x, deterministic=True))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)/"corpus"
        stage.mkdir()
        for split_index, (split, size) in enumerate(splits.items(), start=stream_offset):
            rng = np.random.default_rng(np.random.SeedSequence([8609, seed, split_index]))
            writer = ResumablePackedSequenceWriter(stage/split, sequence_length=CONTEXT+1,
                      num_sequences=size, shard_sequences=size, metadata=dict(corpus="random_teacher_v1",
                      teacher=identity, split=split, split_key=[8609, seed, split_index], batch=BATCH,
                      temperature=temperature, initial_token=f"uniform_0_to_{vocab_size - 1}"))
            for offset in range(0, size, BATCH):
                start = rng.integers(vocab_size, size=BATCH, dtype=np.int32)
                uniforms = rng.random((CONTEXT, BATCH), dtype=np.float32)
                tokens, logits = generate(params, start, uniforms)
                if offset == 0:
                    native = np.asarray(full(params, tokens[:8,:-1]))
                    error = np.max(np.abs(native - np.asarray(logits[:8])))
                    if not np.isfinite(error) or error > 2e-4:
                        raise ValueError(f"Teacher decoder parity failed: {error}")
                    print(f"{split} max absolute logit difference {error:.6g}", flush=True)
                writer.write(np.asarray(tokens))
            writer.finish()
            print(f"{family} teacher {seed} {split} {size} sequences", flush=True)
        if destination.exists():
            for split in splits:
                load_packed_manifest(destination/split/"manifest.json")
                if (destination/split/"manifest.json").read_bytes() != (stage/split/"manifest.json").read_bytes():
                    raise ValueError(f"Existing {destination}/{split} differs")
        else:
            stage.rename(destination)


def extend_training(directory, family, seed):
    """Append three budgets from a fresh RNG stream while preserving the original shard."""
    _, parent = load_packed_manifest(directory / "train" / "manifest.json")
    if len(parent["shards"]) != 1 or parent["num_sequences"] != SPLITS["train"]:
        raise ValueError("Expected the original random-teacher training corpus")
    destination = directory / "train_4x"
    with TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        teacher_meta = parent["metadata"]["teacher"]
        build(stage / "suffix", family, seed, splits={"train": 3 * SPLITS["train"]}, stream_offset=3,
              temperature=parent["metadata"]["temperature"],
              fixed_coefficients=teacher_meta.get("fixed_coefficients"),
              **teacher_meta.get("architecture", {}))
        suffix_dir = stage / "suffix" / "train"
        _, suffix = load_packed_manifest(suffix_dir / "manifest.json")
        if suffix["metadata"]["teacher"] != parent["metadata"]["teacher"]:
            raise ValueError("Appended data uses a different teacher")
        out = stage / "combined"
        out.mkdir()
        first, = parent["shards"]
        last, = suffix["shards"]
        os.link(directory / "train" / first["path"], out / first["path"])
        last_name = "shard-00001.npy"
        (suffix_dir / last["path"]).rename(out / last_name)
        manifest = dict(parent, num_sequences=parent["num_sequences"] + suffix["num_sequences"],
                        num_tokens=parent["num_tokens"] + suffix["num_tokens"],
                        metadata=dict(parent["metadata"], appended_split_key=suffix["metadata"]["split_key"]),
                        shards=[first, dict(last, path=last_name, sequence_start=parent["num_sequences"])])
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        load_packed_manifest(out / "manifest.json")
        if destination.exists():
            _, current = load_packed_manifest(destination / "manifest.json")
            if current != manifest:
                raise ValueError("An existing extended corpus differs")
        else:
            out.rename(destination)


def _parse_coefficients(raw: str | None):
    if raw is None:
        return None
    return [float(part.strip()) for part in raw.split(",") if part.strip()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("family", choices=("exp","poly"))
    parser.add_argument("seed", type=int)
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature for a new corpus")
    parser.add_argument("--num-layers", type=int, help="Teacher depth (default 3)")
    parser.add_argument("--degree", type=int, help="Degree of the polynomial teacher in the pair (default 4)")
    parser.add_argument("--hidden-size", type=int, help="Teacher hidden size (default 128)")
    parser.add_argument("--num-heads", type=int, help="Teacher attention head count (default 4)")
    parser.add_argument("--qk-head-dim", type=int, help="Teacher Q/K head width (default 32)")
    parser.add_argument("--value-head-dim", type=int, help="Teacher value head width (default 32)")
    parser.add_argument("--intermediate-size", type=int, help="Teacher SwiGLU intermediate width (default 384)")
    parser.add_argument("--vocab-size", type=int, help="Teacher vocabulary size (default 128)")
    parser.add_argument("--fixed-coefficients", type=str, default=None,
                        help="Comma-separated ordinary-power coefficients shared across all layers and heads")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full-budget", action="store_true", help="Build the original splits and append three training budgets")
    mode.add_argument("--extend", action="store_true", help="Append fresh training sequences to reach four times the original budget")
    args=parser.parse_args()
    destination = args.root / f"{args.family}_{args.seed}"
    overrides = (args.temperature, args.num_layers, args.degree, args.hidden_size, args.num_heads,
                 args.qk_head_dim, args.value_head_dim, args.intermediate_size, args.vocab_size,
                 args.fixed_coefficients)
    if args.extend and any(value is not None for value in overrides):
        parser.error("--extend inherits the original corpus temperature and architecture")
    if not args.extend:
        arch = {k: (getattr(args, k) if getattr(args, k) is not None else v) for k, v in DEFAULT_ARCHITECTURE.items()}
        build(destination, args.family, args.seed, temperature=1 if args.temperature is None else args.temperature,
              fixed_coefficients=_parse_coefficients(args.fixed_coefficients), **arch)
    if args.extend or args.full_budget:
        extend_training(destination, args.family, args.seed)
