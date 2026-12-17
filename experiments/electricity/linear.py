"""Electricity controls for fixed linear and low-degree learned attention."""
import argparse
from dataclasses import replace
import hashlib
from itertools import product
import json
import subprocess
import sys

from experiments.electricity import data, horizon_ridge, native_recipe, prepare, prepare_horizon
from scaffolds.records import create_run, load_study, regenerate_index, update_record
from scaffolds.transformer.configs import config_to_dict, validate_config

VARIANTS = ("linear", "affine", "query1", "query2")
SHAPES = (prepare_horizon.ORIGINAL, *prepare_horizon.LARGER)
SEEDS = prepare_horizon.SEEDS


def recipe(variant, heads, mode, seed, *, shape):
    """Match the day-independent controls, including the training-only ridge fit."""
    if variant not in VARIANTS or heads not in (1, 2, 4) or mode not in ("direct", "residual"):
        raise ValueError("Unknown linear forecasting comparison")
    if shape not in SHAPES:
        raise ValueError("Unknown forecasting shape")
    depth, width = shape
    rate = .001 if shape == prepare_horizon.ORIGINAL else .0001
    family = "query" if variant in ("query1", "query2") else "static"
    cfg = prepare.neural(family, "all", seed, rate, depth=depth, width=width,
                         constant_feature=True, degree=2 if variant == "query2" else 1)
    dim = width // heads
    cfg.model = replace(cfg.model, num_heads=heads, num_kv_heads=heads, qk_head_dim=dim, value_head_dim=dim)
    if variant == "linear":
        # Explicitly fix p(s) = s. The default degree-one Taylor kernel is 1 + s.
        cfg.model = replace(cfg.model, attention_coefficients="fixed", attention_fixed_coefficients=(0., 1.),
                            attention_coefficient_sharing="global", attention_coefficient_scale="none")
    settings = cfg.data.dataset_config
    settings.update(linear_variant=variant, forecast_mode=mode)
    if mode == "residual":
        settings["ridge"] = horizon_ridge.RECIPE.copy()
    cfg.train.wandb_run_name = f"electricity-linear-l{depth}d{width}-{variant}-{mode}-h{heads}-s{seed}"
    validate_config(cfg)
    return cfg


def grid():
    """Each consecutive triple compares the three scales for one setting."""
    axes = SEEDS, (1, 4, 2), ("residual", "direct")
    for seed, heads, mode, variant, shape in product(*axes, VARIANTS, SHAPES):
        cfg = recipe(variant, heads, mode, seed, shape=shape)
        yield cfg.train.wandb_run_name, config_to_dict(cfg)
    for seed, heads, mode, shape in product(*axes, SHAPES):
        cfg = native_recipe.gdn_recipe(heads, mode, seed, shape=shape)
        yield cfg["train"]["wandb_run_name"], cfg


def _native_receipts(runs):
    # The shared receipt tool records the JAX loader's rejection of a native
    # recipe. FLA has its own runtime acceptance checks on GPU.
    paths = [run / "config.yaml" for run in runs]
    result = subprocess.run([sys.executable, "-m", "scaffolds.transformer.receipt", "--keys", *map(str, paths)],
                            cwd=prepare.ROOT, text=True, stdout=subprocess.PIPE, check=True)
    for path, line in zip(paths, result.stdout.splitlines(), strict=True):
        receipt = json.loads(line)
        if (receipt.pop("recipe") != str(path)
                or receipt.get("error") != "ValueError: Unknown config key <recipe>.implementation"):
            raise ValueError(f"Unexpected JAX loader result for {path}: {receipt}")
        update_record(path.parent, {"receipt": receipt})


def allocate(*, dry_run=False):
    """Print the ordered array IDs, or just the proposed names in dry-run mode."""
    planned = list(grid())
    if len({name for name, _ in planned}) != len(planned):
        raise ValueError("Overlapping settings")
    study = load_study(prepare.STUDY)
    lock = prepare.ROOT / "scaffolds/transformer/uv.lock"
    native_lock = lock.parent / "native_fla/uv.lock"
    if (study["dataset"] != data.manifest()
            or study["dependency_lock_sha256"] != hashlib.sha256(lock.read_bytes()).hexdigest()
            or native_recipe.LOCK != hashlib.sha256(native_lock.read_bytes()).hexdigest()):
        raise ValueError("Study dataset or dependency lock changed")
    jax_runs, native = {}, []
    for name, cfg in planned:
        if dry_run:
            print(name)
            continue
        run = create_run(prepare.STUDY, cfg, name, defer_index=True)
        update_record(run, {"home_cluster": study["home_cluster"], "seed": cfg["train"]["seed"]})
        if cfg.get("implementation") == "native_fla":
            native.append(run)
        else:
            jax_runs[run] = cfg
        print(run.name, flush=True)
    if not dry_run:
        _native_receipts(native)
        prepare.fill_receipts(jax_runs)
        regenerate_index(prepare.STUDY)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    allocate(dry_run=parser.parse_args().dry_run)
