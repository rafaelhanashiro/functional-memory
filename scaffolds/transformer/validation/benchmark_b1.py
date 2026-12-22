"""Benchmark full B1 attention and compare synthetic model timings with cuDNN softmax.

Run each full-model case in a fresh process for an independent allocator peak.
This qualification never opens the recipe's output directory or training data.
"""
import argparse
from functools import partial
import json
import math
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from scaffolds.transformer.validation.blocked_attention_benchmark import (
    load_model_config, measure, micro_step_program,
)


def _layer(batch, iterations, precisions):
    from scaffolds.transformer.attention import b1
    from scaffolds.transformer.attention.backends import fused_b1

    rng = np.random.default_rng(42)
    shape = (batch, 2048, 14, 64)
    q, k, v, do = (jnp.asarray(rng.standard_normal(shape, dtype=np.float32), jnp.bfloat16)
                   for _ in range(4))
    # Start away from the zero broad branch, with different cutoffs per head.
    a = jnp.asarray(rng.normal([1., -.1], [.25, .15], (*shape[:-1], 2)), jnp.float32)
    r = jnp.linspace(4., 7., shape[2])
    operands = (q, k, v, a, r, do.astype(jnp.float32))

    def benchmark(fn):
        def program(*args):
            y, backward = jax.vjp(fn, *args[:-1])
            return (y, *backward(args[-1]))

        timing, result, _ = measure(program, operands, warmup=3, iterations=iterations)
        return timing, result

    timing, ref = benchmark(partial(b1._strips, mode="full", strip_size=b1.STRIP_SIZE))
    report = {"strips": timing}
    for prec in precisions:
        elapsed, fused = benchmark(partial(fused_b1.attention, precision=prec, bf16_cotangent=True))
        errors = {}
        for name, expected, actual in zip(("out", "dq", "dk", "dv", "da", "dr"), ref, fused, strict=True):
            if actual.shape != expected.shape or actual.dtype != expected.dtype:
                raise RuntimeError(f"{name} disagrees in shape or dtype")
            x, y = expected.astype(jnp.float32), actual.astype(jnp.float32)
            error = float(jnp.linalg.norm(y - x) / jnp.maximum(jnp.linalg.norm(x), 1e-12))
            if not math.isfinite(error):
                raise RuntimeError(f"Nonfinite {name} error for {prec}")
            errors[name] = error
        report[prec] = {"timing": elapsed, "relative_l2_vs_strips": errors,
                        "speedup": timing["median_ms"] / elapsed["median_ms"]}
    return report


def _updates(config, iterations):
    """Run complete single-device updates on synthetic tokens already on the GPU."""
    from scaffolds.transformer.training import loop
    from scaffolds.transformer.training.state import create_state

    micro, accumulation = loop.resolve_gradient_accumulation(config)
    if accumulation < 2 or config.optim.coefficient_penalty or config.train.query_gradient_dynamics:
        raise ValueError("Expected accumulated updates without extra penalties or gradient probes")
    rng = jax.random.PRNGKey(config.train.seed)
    state = create_state(config, rng)
    initial_radius = (np.asarray(state.params["b1_cutoff_bias"][...])
                      if config.model.attention_b1_learn_cutoff else None)
    samples, numerics = [], []
    tokens = np.random.default_rng(config.train.seed)
    for index in range(2 + iterations):
        batch = jnp.asarray(tokens.integers(0, config.model.vocab_size,
                                           (accumulation, micro, config.data.sequence_length), dtype=np.int32))
        keys = jax.random.split(jax.random.fold_in(rng, index), accumulation)
        jax.block_until_ready((state, batch, keys))
        start = time.perf_counter()
        state, loss, checks, *_ = jax.block_until_ready(loop.accumulated_train_step(
            state, batch, keys, check_all_gradients=True, collect_telemetry=not config.model.remat))
        elapsed = time.perf_counter() - start
        if not np.isfinite(float(loss)) or not np.isfinite(np.asarray(checks)).all():
            raise RuntimeError(f"Nonfinite synthetic update {index + 1}")
        numerics.append(np.asarray(checks).tolist())
        if index >= 2:
            samples.append(elapsed)
    projection_norms = None
    if config.model.attention_b1 == "full":
        kernels = np.asarray(state.params["b1_kernel"][...])
        norms = np.linalg.norm(kernels, axis=-2)
        if not (norms > 0).all():
            raise RuntimeError("A B1 projection stayed zero")
        projection_norms = norms.min(axis=(0, 1)).tolist()
    cutoff_change = None
    if initial_radius is not None:
        cutoff_change = float(np.max(np.abs(np.asarray(state.params["b1_cutoff_bias"][...]) - initial_radius)))
        if not cutoff_change > 0:
            raise RuntimeError("The learned B1 cutoff stayed at initialization")
    return {"global_batch": config.data.batch_size, "accumulation": accumulation,
            "warmup": 2, "seconds_per_update": float(np.median(samples)), "samples_seconds": samples,
            "loss_grad_norm_param_norm": numerics, "min_projection_norm": projection_norms,
            "max_cutoff_bias_change": cutoff_change}


def _evaluation(config, iterations):
    """Time warm validation batches and the separate per-validation diagnostics."""
    from scaffolds.transformer.acceptance import remaining_work_counts
    from scaffolds.transformer.training import loop
    from scaffolds.transformer.training.diagnostics import attention_diagnostics, fixed_diagnostic_sample
    from scaffolds.transformer.training.state import create_state

    state = create_state(config, jax.random.PRNGKey(config.train.seed))
    sample, provenance = fixed_diagnostic_sample(config)
    diagnostics = []
    for i in range(iterations + 1):
        start = time.perf_counter()
        report = attention_diagnostics(state, config, sample, provenance)
        if not report["valid"]:
            raise RuntimeError(f"Invalid attention diagnostics: {report['issues']}")
        if i:
            diagnostics.append(time.perf_counter() - start)

    batches = []
    loss = loop.evaluate(state, loop.make_eval_iterator(config.data), iterations + 1,
                         eval_seed=config.train.seed, micro_batch_size=config.train.micro_batch_size,
                         batch_seconds=batches)
    if not math.isfinite(loss):
        raise RuntimeError("Nonfinite evaluation loss")
    validations, checkpoints = remaining_work_counts(config)
    seconds = np.median(batches[1:]) * config.train.eval_batches + np.median(diagnostics)
    return {"validation_events": validations, "checkpoint_events": checkpoints,
            "batches_per_validation": config.train.eval_batches, "samples_seconds": batches[1:],
            "diagnostic_seconds": diagnostics, "projected_validation_seconds": float(seconds * validations)}


def _model(recipe, backend, batch, iterations, case):
    from scaffolds.transformer.configs import validate_config

    config = load_model_config(recipe, micro_batch=batch, backend=backend)
    validate_config(config)
    if backend == "cudnn":
        if (config.model.attention_b1 != "none" or not config.model.attention_normalization
                or config.model.attention_degree is not None):
            raise ValueError("Expected a softmax control recipe for cuDNN")
    elif config.model.attention_b1 != "full":
        raise ValueError("Expected a full B1 recipe")
    if case == "evaluation":
        return {"recipe": str(recipe), "backend": backend, **_evaluation(config, iterations)}
    if case == "update":
        return {"recipe": str(recipe), "backend": backend, **_updates(config, iterations)}
    state, program, _ = micro_step_program(config, variant=None)
    tokens = jnp.asarray(np.random.default_rng(config.train.seed).integers(
        0, config.model.vocab_size, (batch, config.data.sequence_length), dtype=np.int32))
    args = (state.params, tokens, jax.random.PRNGKey(config.train.seed))
    timing, (nll, grads), _ = measure(program, args, warmup=2, iterations=iterations)
    peak = (jax.local_devices()[0].memory_stats() or {}).get("peak_bytes_in_use")
    loss, norm = float(nll), float(optax.tree.norm(grads))
    if not math.isfinite(loss) or not math.isfinite(norm):
        raise RuntimeError("Nonfinite model loss or gradient norm")
    return {"recipe": str(recipe), "backend": backend, "timing": timing,
            "nll": loss, "grad_norm": norm, "peak_bytes_in_use": peak,
            "estimated_seconds_per_update": timing["median_ms"] * config.data.batch_size / batch / 1e3}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    sub = parser.add_subparsers(dest="case", required=True)
    layer = sub.add_parser("layer")
    layer.add_argument("--precisions", nargs="+", choices=("ieee", "split"), default=["ieee", "split"])
    for case in ("model", "update", "evaluation"):
        model = sub.add_parser(case)
        model.add_argument("--recipe", type=Path, required=True)
        model.add_argument("--backend", choices=("blocked", "fused", "cudnn"), required=True)
    args = parser.parse_args()
    if args.micro_batch <= 0 or args.iterations <= 0 or jax.default_backend() != "gpu":
        parser.error("A GPU and positive micro-batch and iteration counts are required")
    if args.case == "layer":
        result = _layer(args.micro_batch, args.iterations, args.precisions)
    else:
        result = _model(args.recipe, args.backend, args.micro_batch, args.iterations, case=args.case)
    result.update(case=args.case, device=jax.local_devices()[0].device_kind, micro_batch=args.micro_batch,
                  job=os.environ.get("SLURM_JOB_ID"), jax=jax.__version__)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
