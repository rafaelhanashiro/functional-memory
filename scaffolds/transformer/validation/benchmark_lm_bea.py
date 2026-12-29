"""Compare BEA product precision on device-resident synthetic LM updates.

Run a separate process for each recipe and precision for independent allocator
peaks. Use the training code with the recipe's actual accumulation schedule.
No training data, run output or checkpoints are read or written.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from scaffolds.transformer.attention import b1
from scaffolds.transformer.configs import load_config, validate_config
from scaffolds.transformer.training.loop import accumulated_train_step
from scaffolds.transformer.training.numerics import requires_update_checks
from scaffolds.transformer.training.state import create_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--precision", choices=("split", "mixed"), required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()
    cfg = load_config(args.config)
    validate_config(cfg)
    if (jax.default_backend() != "gpu" or cfg.model.attention_backend != "fused"
            or cfg.model.attention_b1 not in b1.BEA_MODES):
        raise ValueError("Expected a fused LM BEA recipe on a GPU")
    # One process per case. Choose the precision before constructing or tracing the model.
    b1.BEA_PRECISION = args.precision
    state = create_state(cfg, jax.random.PRNGKey(cfg.train.seed))
    batch, micro = cfg.data.batch_size, cfg.train.micro_batch_size
    if not micro or batch % micro:
        raise ValueError("An explicit microbatch dividing the global batch is required")
    shape = (batch // micro, micro, cfg.data.sequence_length)
    generator = np.random.default_rng(cfg.train.seed)
    tokens = jax.device_put(generator.integers(0, cfg.model.vocab_size, shape, dtype=np.int32))
    keys = jax.random.split(jax.random.PRNGKey(1), shape[0])
    jax.block_until_ready((state, tokens, keys))
    print("benchmark", cfg.model.attention_b1, args.precision, shape, flush=True)
    times, losses = [], []
    for i in range(args.warmup + args.iterations):
        start = perf_counter()
        result = accumulated_train_step(state, tokens, keys,
                                        check_all_gradients=requires_update_checks(cfg.model))
        jax.block_until_ready(result)
        elapsed = perf_counter() - start
        state, loss = result[:2]
        losses.append(float(loss))
        if not np.isfinite(losses[-1]):
            raise RuntimeError("Non-finite LM update")
        if i >= args.warmup:
            times.append(elapsed)
    device = jax.devices()[0]
    print(json.dumps(dict(mode=cfg.model.attention_b1, precision=args.precision, gpu=device.device_kind,
                          remat=cfg.model.remat, shape=shape, losses=losses,
                          seconds=times, median_seconds=float(np.median(times)),
                          peak_gib=device.memory_stats()["peak_bytes_in_use"] / 2**30)), flush=True)


if __name__ == "__main__":
    main()
