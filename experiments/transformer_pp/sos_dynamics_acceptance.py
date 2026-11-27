"""Qualify the gradient diagnostic on the degree-eight exp-prefactored query SoS."""
from dataclasses import replace
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments.transformer_pp.evaluate_per_position import verify_checkpoint
from scaffolds.records import load_run
from scaffolds.transformer.acceptance import attention_spec, main as shared_acceptance
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.configs.loader import config_to_dict
from scaffolds.transformer.data.packed import PackedBatchIterator, manifest_fingerprint
from scaffolds.transformer.training.coefficient_fit import restore_parent
from scaffolds.transformer.training.query_dynamics import make_probe, measure_batch

RUNS = Path(__file__).resolve().parent / "runs"
SOURCE = "r39d0469cc122"
SOURCE_CONFIG_SHA256 = "71a089a89c67d4157aaeab4ef8f6f0fe25c199e924cf5b95ab44cb64108c27ab"
# A Kennel checkpoint of the same score and coefficient functions at the original learning rate.
QUALIFICATION_SOURCE = "raeaa47865867"
QUALIFICATION_CHECKPOINT_SHA256 = "489c8618c3465b614ab0f65a15861617c1283326d0105ae9e0c9ba5910bdcd2e"


def check_recipe(config):
    source_path = RUNS / SOURCE / "config.yaml"
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != SOURCE_CONFIG_SHA256:
        raise ValueError("Unexpected source SoS training recipe")
    source = load_config(source_path)
    identity = load_run(RUNS / SOURCE)["data_identity"]
    for split in ("train", "eval"):
        field = f"{split}_manifest"
        if manifest_fingerprint(getattr(config.data, field)) != identity[field + "_sha256"]:
            raise ValueError(f"The {split} manifest differs from the source run")
    source.data = replace(source.data, train_manifest=config.data.train_manifest,
                          eval_manifest=config.data.eval_manifest)
    source.train = replace(source.train, query_gradient_dynamics=True, source_commit=config.train.source_commit,
                           workdir=config.train.workdir, checkpoint_dir=config.train.checkpoint_dir,
                           wandb_run_name=config.train.wandb_run_name)
    if config_to_dict(source) != config_to_dict(config):
        raise ValueError("SoS diagnostic rerun differs from the source outside instrumentation and run identity")


def check_measurements(measured):
    if not np.isfinite(measured["nll"]):
        raise ValueError("Nonfinite probe loss")
    for role in ("bias", "amplitude"):
        # Both decompositions must reconstruct the native gradient of the stored factor coordinates.
        for suffix in ("_relative_error", "_geometry_relative_error"):
            error = measured[role + suffix]
            if not np.isfinite(error) or error > .025:
                raise ValueError(f"Invalid {role}{suffix} in the SoS gradient probe: {error}")
        signed, mass = measured[role + "_signed"], measured[role + "_abs"]
        if not (np.isfinite(mass).all() and mass.max() > 0
                and np.all(np.abs(signed) <= mass * 1.0001 + 1.e-8)):
            raise ValueError(f"Invalid per-query absolute mass for {role}")


def check_checkpoint(config):
    check_recipe(config)
    checkpoint = load_run(RUNS / QUALIFICATION_SOURCE)["selected_checkpoint"]
    if checkpoint["sha256"] != QUALIFICATION_CHECKPOINT_SHA256 or checkpoint["step"] != 7500:
        raise ValueError("Unexpected SoS qualification checkpoint")
    verify_checkpoint(dict(checkpoint_path=checkpoint["path"], checkpoint_files=checkpoint["files"]))
    graph, params = restore_parent(config, Path(checkpoint["path"]))
    start = (6376 - 1) * config.data.batch_size + 210
    tokens = next(PackedBatchIterator(config.data.train_manifest, batch_size=4,
                                      sequence_length=config.data.sequence_length, start_sequence=start))
    measured = measure_batch(make_probe(graph, config.model), params, tokens)
    check_measurements(measured)
    facts = {key: float(value) for key, value in measured.items()
             if key == "nll" or key.endswith("_relative_error")}
    return dict(training_source=SOURCE, qualification_source=QUALIFICATION_SOURCE, step=7500,
                sequence_start=start, batch_sha256=measured["batch_sha256"], **facts)


def check_pilot(config, outcome, validation):
    result = subprocess.run(
        [sys.executable, "-m", "experiments.transformer_pp.sos_dynamics_acceptance",
         "--checkpoint-probe", str(config.train.workdir / "config.yaml")],
        env={**os.environ, "JAX_PLATFORMS": "cuda"}, text=True, stdout=subprocess.PIPE, check=True,
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


def spec(config, *, entry_module):
    check_recipe(config)
    base = attention_spec(config, entry_module=entry_module)
    return replace(base, check_config=check_recipe, required_backend="mosaic", check_pilot=check_pilot,
                   cpu_tests=(*base.cpu_tests, "scaffolds/transformer/tests/test_query_gradient_dynamics.py",
                              "scaffolds/transformer/tests/test_sos_gradient_dynamics.py",
                              "experiments/transformer_pp/tests/test_sos_dynamics_acceptance.py"))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--checkpoint-probe":
        print(json.dumps(check_checkpoint(load_config(sys.argv[2]))))
    else:
        shared_acceptance(partial(spec, entry_module=__name__))
