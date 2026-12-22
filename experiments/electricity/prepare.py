"""Allocate immutable recipes and model receipts for the customer-transfer experiment."""
import argparse
from dataclasses import replace
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys

import yaml

from experiments.electricity import data
from scaffolds.records import create_run, load_study, regenerate_index, update_record
from scaffolds.transformer.configs import (
    Config, DataConfig, OptimConfig, TrainConfig, config_to_dict, validate_config,
)
from scaffolds.transformer.configs.forecast import forecast_model
from scaffolds.transformer.data.corpora.electricity.build import MANIFEST

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
METHODS = ("softmax", "exp", "static", "query")
ALL_METHODS = (*METHODS, "b1", "sos", "linear", "gdn")
BATCH = 64


def sos_model(model, degree):
    if degree not in (4, 8):
        raise ValueError("Expected a degree-four or degree-eight query SoS model")
    # Apply Taylor initialization to each factor without factorial order scaling.
    return replace(model, attention_degree=degree,
                   attention_score_transform="softplus", attention_score_prefactor="exp",
                   attention_coefficient_parameterization="sum_of_squares",
                   attention_coefficient_scale="none", attention_coefficient_amplitude_scale="none")


def neural(variant, objective, seed, lr, *, depth=4, width=128, customers=241, degree=4,
           steps=10000, patch=8, context=336, customer_offset=0, constant_feature=True):
    if not 1 <= customers <= 241 or objective not in ("last", "all", "random"):
        raise ValueError("Expected last, all or random and a valid number of training customers")
    if context < 336 or any(size % patch for size in (*data.CONTEXTS, context)) or steps % 500:
        raise ValueError("Use whole patches for all lengths, and a multiple of 500 updates")
    val_every = 500 if steps <= 10000 else 1000
    if steps % val_every:
        raise ValueError("Training length must be divisible by the evaluation cadence")
    settings = dict(context=context, patch=patch, horizon=data.HORIZON, objective=objective,
                    customers=customers, selection_context=336, scale="causal_prefix",
                    protocol=data.SPLIT_VARIANCE)
    data.training_ids(customers, customer_offset)
    if customer_offset:
        settings["customer_offset"] = customer_offset
    if constant_feature:
        settings["constant_feature"] = True
    manifest = str(MANIFEST.resolve().relative_to(ROOT))
    positions = context // patch
    inputs = DataConfig(source="packed", dataset_name="ElectricityHourly", text_field="load",
                        train_manifest=manifest, eval_manifest=manifest, dataset_config=settings,
                        batch_size=BATCH, sequence_length=positions, shuffle_seed=seed)
    family = {"linear": "static", "sos": "query"}.get(variant, variant)
    model = forecast_model(family, positions, layers=depth, width=width, degree=1 if variant == "linear" else degree)
    if variant == "linear":
        # Fixed p(s) = s has no constant term. The degree-one Taylor polynomial is 1 + s.
        model = replace(model, attention_coefficients="fixed", attention_fixed_coefficients=(0., 1.),
                        attention_coefficient_sharing="global", attention_coefficient_scale="none")
        inputs.dataset_config["linear_variant"] = "linear"
    elif variant == "sos":
        model = sos_model(model, degree)
    opt = OptimConfig(learning_rate=lr, min_learning_rate=lr/10, weight_decay=0.01,
                      grad_clip_norm=1., warmup_steps=round(.05 * steps),
                      cosine_decay_steps=steps, total_steps=steps)
    degree_label = str(degree) if variant in ("static", "query", "sos") else ""
    name = (f"electricity-{variant}{degree_label}-{objective}-l{depth}d{width}-n{customers}"
            f"-c{context}-p{patch}-s{seed}-lr{lr:g}-t{steps}")
    if customer_offset:
        name += f"-offset{customer_offset}"
    if constant_feature:
        name += "-constant"
    name += "-split-variance"
    training = TrainConfig(seed=seed, dtype="float32", source_commit="auto", micro_batch_size=BATCH,
                           log_every=val_every, eval_every=val_every, ckpt_every=val_every,
                           eval_batches=14, wandb_mode="online", wandb_group=STUDY.name, wandb_run_name=name)
    config = Config(data=inputs, model=model, optim=opt, train=training)
    validate_config(config)
    return config


def baseline_recipe():
    return "electricity-baselines-split-variance-full", dict(
        baselines=["repeat1", "repeat24", "repeat168", "ridge"], protocol=data.SPLIT_VARIANCE,
        contexts=list(data.CONTEXTS), horizon=data.HORIZON, ridge_alphas=list(data.RIDGE),
        ridge_samples=640000, seed=11)


def recipes(args):
    if args.baselines:
        yield baseline_recipe()
    for offset, n, lr, seed, objective, method in itertools.product(
            args.offsets, args.customers, args.rates, args.seeds, args.objectives, args.methods):
        for degree in (args.degrees if method in ("static", "query", "sos") else [4]):
            config = neural("query" if method == "gdn" else method, objective, seed, lr,
                            depth=args.depth, width=args.width,
                            customers=n, degree=degree, steps=args.steps, patch=args.patch, context=args.context,
                            customer_offset=offset, constant_feature=args.constant_feature)
            recipe = config_to_dict(config)
            if method == "gdn":
                from experiments.electricity.native_recipe import ablation_recipe
                recipe = ablation_recipe(recipe)
            yield recipe["train"]["wandb_run_name"], recipe


def fill_receipts(runs):
    proc = subprocess.run([sys.executable, "-m", "scaffolds.transformer.receipt",
                           *(str(run / "config.yaml") for run in runs)],
                          cwd=ROOT, text=True, stdout=subprocess.PIPE, check=True)
    for (run, recipe), line in zip(runs.items(), proc.stdout.splitlines(), strict=True):
        receipt = json.loads(line)
        receipt.pop("recipe")
        receipt.pop("key", None)
        if recipe.get("implementation") == "native_fla":
            if receipt.get("error") != "ValueError: Unknown config key <recipe>.implementation":
                raise ValueError(f"Unexpected JAX loader result for native recipe {run}: {receipt}")
        elif "error" in receipt and "model" in recipe:
            raise ValueError(f"{run} {receipt['error']}")
        update_record(run, {"receipt": receipt})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baselines", action="store_true")
    cli.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 37])
    cli.add_argument("--rates", nargs="+", type=float, default=[.0001, .001])
    cli.add_argument("--customers", nargs="+", type=int, default=[241])
    cli.add_argument("--offsets", nargs="+", type=int, default=[0])
    cli.add_argument("--constant-feature", action=argparse.BooleanOptionalAction, default=True)
    cli.add_argument("--objectives", nargs="+", choices=["last", "all", "random"], default=["last", "all"])
    cli.add_argument("--methods", nargs="+", choices=ALL_METHODS, default=METHODS)
    cli.add_argument("--degrees", nargs="+", type=int, default=[4])
    cli.add_argument("--steps", type=int, default=10000)
    cli.add_argument("--depth", type=int, default=4)
    cli.add_argument("--width", type=int, default=128)
    cli.add_argument("--context", type=int, default=336)
    cli.add_argument("--patch", type=int, default=8)
    cli.add_argument("--dry-run", action="store_true")
    args = cli.parse_args()
    allocate(list(recipes(args)), args.dry_run)


def allocate(planned, dry_run):
    if len({name for name, _ in planned}) != len(planned):
        raise ValueError("Overlapping settings")
    study = yaml.safe_load((STUDY / "sweep.yaml").read_bytes()) if dry_run else load_study(STUDY)
    lock = ROOT / "scaffolds/transformer/uv.lock"
    if (study["dataset"] != data.manifest() or
            study["dependency_lock_sha256"] != hashlib.sha256(lock.read_bytes()).hexdigest()):
        raise ValueError("Study dataset or dependency lock changed")
    if not dry_run:
        existing = {run["label"] for run in study["runs"]}
        if any(name in existing for name, _ in planned):
            raise ValueError("A planned label already exists in this study")
    runs = {}
    if any(cfg.get("implementation") == "native_fla" for _, cfg in planned):
        from experiments.electricity import native_recipe
        native_lock = lock.parent / "native_fla/uv.lock"
        if native_recipe.LOCK != hashlib.sha256(native_lock.read_bytes()).hexdigest():
            raise ValueError("Native FLA dependency lock changed")
    for name, recipe in planned:
        if dry_run:
            print(name)
            continue
        run = create_run(STUDY, recipe, name, defer_index=True)
        update_record(run, {"home_cluster": study["home_cluster"], "seed": recipe.get("train", recipe)["seed"]})
        print(run.name, name, flush=True)
        runs[run] = recipe
    if runs:
        fill_receipts(runs)
        regenerate_index(STUDY)


if __name__ == "__main__":
    main()
