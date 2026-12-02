"""Qualify the full-context signed-weight margin and measure its cost against the signed model on this GPU."""
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

from scaffolds.transformer.acceptance import attention_spec, main as shared_acceptance
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.configs.loader import config_to_dict

from .calibrate_weight_margin import CONTROLS, STUDY


def check_recipe(config):
    mode = config.model.attention_coefficient_conditioning
    signed = load_config(STUDY / "runs" / CONTROLS[mode] / "config.yaml")
    calibration = json.loads((Path(config.train.workdir) / "weight_margin_calibration.json").read_text())
    if calibration["control"] != CONTROLS[mode]:
        raise ValueError("Mismatched signed calibration")
    signed.model = replace(signed.model, attention_head_rms_prescale="max_abs")
    signed.optim = replace(signed.optim, weight_margin_strength=calibration["strength"],
                           weight_margin_thresholds=calibration["thresholds"])
    signed.train = replace(signed.train, workdir=config.train.workdir, checkpoint_dir=config.train.checkpoint_dir,
                           source_commit=config.train.source_commit, wandb_run_name=config.train.wandb_run_name)
    if config_to_dict(config) != config_to_dict(signed):
        raise ValueError("The treatment differs from its paired signed recipe")


def throughput(config):
    import jax
    import jax.numpy as jnp
    from scaffolds.transformer.data.packed import PackedBatchIterator
    from scaffolds.transformer.training.loop import accumulated_train_step
    from scaffolds.transformer.training.state import create_state

    state = create_state(config, jax.random.key(config.train.seed))
    micro = config.train.micro_batch_size
    batch = next(PackedBatchIterator(config.data.train_manifest, batch_size=config.data.batch_size,
                                     sequence_length=config.data.sequence_length))
    batch = jnp.asarray(batch.reshape(-1, micro, batch.shape[-1]))
    rngs = jax.random.split(jax.random.key(17), batch.shape[0])
    kwargs = dict(collect_telemetry=True, query_gradient_dynamics=True, check_all_gradients=True)
    margin = (config.optim.weight_margin_strength, config.optim.weight_margin_thresholds)
    def update(regularized):
        result = accumulated_train_step(state, batch, rngs, **kwargs, **({"weight_margin": margin} if regularized else {}))
        jax.block_until_ready(result)
        if not bool(jnp.isfinite(result[1])):
            raise ValueError("Nonfinite benchmark update")
    update(False)
    update(True)
    timings = {False: [], True: []}
    for order in ([False,True], [True,False], [False,True]):
        for enabled in order:
            start = time.perf_counter()
            update(enabled)
            timings[enabled].append(time.perf_counter()-start)
    signed, treatment = (statistics.median(timings[k]) for k in (False,True))
    return dict(signed_seconds=signed, margin_seconds=treatment, ratio=treatment/signed,
                signed_samples=timings[False], margin_samples=timings[True], gpu=jax.devices()[0].device_kind)


def check_pilot(config, outcome, validation):
    path = Path(config.train.workdir)
    result = subprocess.run([sys.executable, "-m", "experiments.transformer_pp.weight_margin_acceptance",
                             "--benchmark", str(path / "config.yaml")], check=True, stdout=subprocess.PIPE, text=True)
    measurements = json.loads(result.stdout.strip().splitlines()[-1])
    (path / "weight_margin_timing.json").write_text(json.dumps(measurements, indent=2)+"\n")
    # A large full-update regression warrants profiling this new kernel before spending the full allocation.
    if measurements["ratio"] > 1.35:
        raise ValueError(f"Margin throughput requires optimization: {measurements}")
    return measurements


def spec(config, *, entry_module):
    check_recipe(config)
    shared = attention_spec(config, entry_module=entry_module)
    return replace(shared, required_backend="mosaic", check_config=check_recipe, check_pilot=check_pilot)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--benchmark"]:
        print(json.dumps(throughput(load_config(sys.argv[2]))))
    else:
        shared_acceptance(partial(spec, entry_module=__name__))
