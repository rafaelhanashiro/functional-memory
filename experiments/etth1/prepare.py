"""Allocate explicit, paired ETTh1 comparisons before freezing the study for launch."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from experiments.etth1.data import ENDS, RIDGE_ALPHAS, SOURCE
from scaffolds.records import create_run, load_study, regenerate_index, update_record
from scaffolds.transformer.configs import (
    Config, DataConfig, ModelConfig, OptimConfig, TrainConfig,
    config_to_dict, load_config, validate_config,
)
from scaffolds.transformer.data.corpora.etth1.build import MANIFEST


STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
VARIANTS = ("softmax", "exp", "static", "query")
BATCH_SIZE = 64


def read_recipe(path: str | Path) -> tuple[Config, dict]:
    config = load_config(path)
    forecast = config.data.dataset_config
    if config.data.dataset_name != "ETTh1" or not isinstance(forecast, dict):
        raise ValueError("Expected an ETTh1 window recipe")
    return config, forecast


def neural_config(
    variant: str, seed: int, context: int, horizon: int, patch_len: int, centering: str,
    learning_rate: float = 1e-3, epochs: int = 50,
) -> Config:
    if variant not in VARIANTS or centering not in ("none", "last", "residual"):
        raise ValueError(f"Unknown attention or centering: {variant}, {centering}")
    if min(context, horizon, patch_len, epochs) <= 0 or context % patch_len:
        raise ValueError("Positive lengths and epochs required, with complete input patches")
    train_examples = ENDS["train"] - context - horizon + 1
    val_examples = ENDS["val"] - ENDS["train"] - horizon + 1
    if min(train_examples, val_examples) <= 0:
        raise ValueError("Context and horizon must fit the chronological splits")
    steps_per_epoch = math.ceil(train_examples / BATCH_SIZE)
    steps = epochs * steps_per_epoch
    positions = context // patch_len
    manifest = str(MANIFEST.relative_to(ROOT))
    data = DataConfig(
        source="packed", dataset_name="ETTh1", text_field=SOURCE["target"],
        train_manifest=manifest, eval_manifest=manifest,
        dataset_config=dict(context=context, horizon=horizon, patch_len=patch_len,
                            centering=centering, epochs=epochs),
        batch_size=BATCH_SIZE, sequence_length=positions, shuffle_seed=seed,
    )
    polynomial = variant in ("static", "query")
    query = variant == "query"
    model = ModelConfig(
        max_seq_len=positions, num_layers=4, hidden_size=128, num_heads=2, num_kv_heads=2,
        qk_head_dim=64, value_head_dim=64, intermediate_size=384, rms_norm_fp32=True,
        qk_norm=True, qk_norm_type="rms_norm", qk_norm_sharing="per_layer",
        qk_norm_initial_scale=None, qk_norm_head_scale=True, initialization="transformer_reference",
        attention_backend="blocked", attention_blocked_implementation="strips",
        attention_degree=4 if polynomial else None, attention_normalization=variant == "softmax",
        attention_output_scaling="none" if variant == "softmax" else "head_rms_norm",
        attention_head_rms_prescale="none" if variant == "softmax" else "max_abs",
        attention_exp_shift="row_max" if variant == "exp" else "none",
        attention_coefficients="learned" if polynomial else "fixed",
        attention_coefficient_sharing="per_head" if polynomial else "global",
        attention_coefficient_scale="factorial" if polynomial else "none",
        attention_coefficient_conditioning="query" if query else "static",
        attention_coefficient_activation="tanh" if query else "identity",
        attention_coefficient_kernel_weight_decay=query,
        attention_coefficient_amplitude_scale="factorial" if query else "none",
        attention_coefficient_amplitude_initial=0.0 if query else 1.0,
        attention_coefficient_projection_initial_std=128 ** -0.5 if query else 0.0,
    )
    optim = OptimConfig(
        learning_rate=learning_rate, min_learning_rate=learning_rate / 10,
        weight_decay=0.01, grad_clip_norm=1.0, warmup_steps=round(0.05 * steps),
        cosine_decay_steps=steps, total_steps=steps,
    )
    label = f"etth1-{context}x{horizon}-p{patch_len}-{centering}-{variant}-s{seed}-lr{learning_rate:g}-e{epochs}"
    train = TrainConfig(
        seed=seed, dtype="float32", source_commit="auto", micro_batch_size=BATCH_SIZE,
        log_every=steps_per_epoch, eval_every=steps_per_epoch, ckpt_every=steps_per_epoch,
        eval_batches=math.ceil(val_examples / BATCH_SIZE),
        wandb_mode="online", wandb_group=STUDY.name, wandb_run_name=label,
    )
    config = Config(data=data, model=model, optim=optim, train=train)
    validate_config(config)
    return config


def recipes(args):
    baseline_windows = set()
    for c, h, p, centering in args.condition or [(336, 96, 1, "none")]:
        context, horizon, patch_len = int(c), int(h), int(p)
        for seed in args.seeds:
            for variant in args.variants:
                config = neural_config(variant, seed, context, horizon, patch_len, centering,
                                       args.learning_rate, args.epochs)
                yield config.train.wandb_run_name, config_to_dict(config)
        if args.baselines and (context, horizon) not in baseline_windows:
            baseline_windows.add((context, horizon))
            yield f"etth1-{context}x{horizon}-baselines", {
                "data": {"dataset_name": "ETTh1", "target": SOURCE["target"],
                         "dataset_config": {"context": context, "horizon": horizon}},
                "baselines": ["last", "day", "linear"],
                "ridge_alphas": list(RIDGE_ALPHAS),
                "selection_metric": "validation_mse",
            }


def record_receipts(runs: dict[Path, dict]) -> None:
    # The receipt CLI caches identical tiny models across contexts, horizons and seeds.
    result = subprocess.run(
        [sys.executable, "-m", "scaffolds.transformer.receipt",
         *(str(run / "config.yaml") for run in runs)],
        cwd=ROOT, text=True, stdout=subprocess.PIPE, check=True,
    )
    for (run, recipe), line in zip(runs.items(), result.stdout.splitlines(), strict=True):
        receipt = json.loads(line)
        receipt.pop("recipe")
        receipt.pop("key", None)
        # Classical baselines have no Transformer model. Record their stable rejection.
        if "error" in receipt and "model" in recipe:
            raise ValueError(f"{run}: {receipt['error']}")
        update_record(run, {"receipt": receipt})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", action="append", nargs=4,
                        metavar=("CONTEXT", "HORIZON", "PATCH_LEN", "CENTERING"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=VARIANTS)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--baselines", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    planned = list(recipes(args))
    if len({label for label, _ in planned}) != len(planned):
        parser.error("Repeated settings in this allocation")
    study = load_study(STUDY)
    dataset = study["dataset"]
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != dataset["manifest_sha256"]:
        parser.error("ETTh1 manifest differs from the study")
    lock = ROOT / "scaffolds/transformer/uv.lock"
    if hashlib.sha256(lock.read_bytes()).hexdigest() != study["dependency_lock_sha256"]:
        parser.error("Transformer lock differs from the study")
    runs = {}
    for label, recipe in planned:
        if args.dry_run:
            print(label)
            continue
        run = create_run(STUDY, recipe, label)
        facts = {"home_cluster": study["home_cluster"], "dataset": dataset}
        if "train" in recipe:
            facts["seed"] = recipe["train"]["seed"]
        update_record(run, facts)
        print(run.name, label, flush=True)
        runs[run] = recipe
    if runs:
        record_receipts(runs)
        regenerate_index(STUDY)


if __name__ == "__main__":
    main()
