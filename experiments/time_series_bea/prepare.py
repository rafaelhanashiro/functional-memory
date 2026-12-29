"""Allocate the requested patch panel against the pinned datasets."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from scaffolds.records import (create_run, load_run, recipe_receipt, regenerate_index, update_record)
from scaffolds.transformer.attention import bea
from scaffolds.transformer.data.lotsa import BatchSampler, digest, names
from scaffolds.transformer.models.architectures.patch_decoder import Decoder

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
MODELS = ("softmax", "tpa_geom", "tpa_l1", "mos", "exp_hrms", "tpa_l2")
PANELS = {8: MODELS, 4: MODELS + ("exp_l2", "exp_geom")}


def panel_tokens(patch, tokens=None):
    """The first token count for each patch size preserves its existing panel."""
    allowed = {8: (2048,), 4: (4096, 2048)}
    if patch not in allowed or (tokens is not None and tokens not in allowed[patch]):
        raise ValueError(f"Unsupported forecast panel P={patch}, T={tokens}")
    return allowed[patch][0] if tokens is None else tokens


def recipe(mechanism, patch=8, *, tokens=None, dot_precision="mixed", gradient_checkpointing=True):
    tokens = panel_tokens(patch, tokens)
    if mechanism not in PANELS[patch]:
        raise ValueError("Mechanism outside this patch panel")
    if dot_precision not in ("mixed", "split") or type(gradient_checkpointing) is not bool:
        raise ValueError("Invalid BEA training options")
    cfg = Decoder(mechanism, patch=patch, remat=gradient_checkpointing, dot_precision=dot_precision)
    basis = mechanism in bea.TWO_BAND
    output_rms = mechanism == "exp_hrms"
    model = dict(
        attention_mechanism="dot_product", attention_kernel=mechanism,
        num_layers=cfg.layers, hidden_size=cfg.width, num_heads=cfg.heads, qk_head_dim=64,
        value_head_dim=64, intermediate_size=3*cfg.width, max_seq_len=tokens,
        initialization="transformer_reference", qk_norm=True, qk_norm_type="rms_norm",
        qk_norm_sharing="per_layer", qk_norm_initial_scale=None, qk_norm_head_scale=True,
        qk_norm_head_scale_initial=cfg.scale, rms_norm_eps=1e-6, rope_theta=10000.,
        attention_normalization=("none" if output_rms else "l2" if mechanism.endswith("_l2")
                                 else "geometric_l1_l2" if mechanism.endswith("_geom") else "l1"),
        attention_output_scaling="head_rms_norm" if output_rms else "none",
        attention_head_rms_prescale="max_abs" if output_rms else "none",
        attention_exp_shift="row_max" if output_rms else "none",
        attention_score_transform="compact_relu" if mechanism.startswith("tpa") else "exp",
        attention_backend="fused")
    # Omit the new field when reproducing the original three-term recipes.
    if dot_precision == "mixed":
        model["attention_dot_precision"] = dot_precision
    if basis:
        model.update(attention_coefficient_orders=[8, 1], attention_coefficients="learned",
                     attention_coefficient_sharing="per_head", attention_coefficient_conditioning="query",
                     attention_coefficient_readout="affine", attention_coefficient_activation="identity",
                     attention_coefficient_initialization="degree8_only",
                     attention_coefficient_readout_scale=cfg.width**-.5,
                     attention_coefficient_input_source="post_rmsnorm", attention_coefficient_kernel_weight_decay=True,
                     attention_degree=8, radius=1.)
    if mechanism.endswith("_geom"):
        model.update(alpha="sigmoid(4*theta)", theta_initial=0.)
    return dict(
        experiment_kind="zero_shot_forecast", model=model,
        data=dict(source="lotsa_synthetic", batch_size=32, sequence_length=tokens,
                  dataset_config=dict(context=patch * tokens, patch=cfg.patch, horizon=cfg.horizon,
                                      scale="causal_prefix", sigma_floor=1e-6, clip=100.,
                                      synthetic=0.2, frequencies=[0.70, 0.20, 0.10],
                                      corpus_cap=500000, corpus_exponent=0.35)),
        train=dict(seed=11, dtype=cfg.dtype, gradient_checkpointing=cfg.remat, save_every=500,
                   log_every=50, point_huber_delta=5., pinball_weight=2., quantiles=[i/10 for i in range(1,10)],
                   evaluation="gift_eval_97", selection="terminal", gradient_event_capture=False),
        optim=dict(name="adamw", beta1=.9, beta2=.95, weight_decay=.01, weight_decay_policy="all",
                   clip=1., eps=1e-8, learning_rate=3.e-4, min_learning_rate=3.e-5,
                   warmup_steps=2500, total_steps=50000))


def decoder(config):
    m = config["model"]
    task = config["data"]["dataset_config"]
    return Decoder(m["attention_kernel"], m["num_layers"], m["hidden_size"], m["num_heads"],
                   task["patch"], task["horizon"], config["train"]["dtype"],
                   config["train"]["gradient_checkpointing"], require_fused=m["attention_backend"] == "fused",
                   dot_precision=m.get("attention_dot_precision", "split"))


def identities(root):
    return {name: digest(root / name / "manifest.json") for name in ("lotsa", "gift_eval")}


def allocate(root, patch=8, *, tokens=None, gradient_checkpointing=None):
    tokens = panel_tokens(patch, tokens)
    manifest = BatchSampler(root / "lotsa").manifest
    if manifest["profile"] != "full" or sorted(c["name"] for c in manifest["corpora"]) != names("full"):
        raise ValueError("Production requires the pinned full LOTSA profile")
    path = STUDY / "sweep.yaml"
    sweep = yaml.safe_load(path.read_text())
    checksums = dict(manifests=identities(root), dependency_lock_sha256=digest(ROOT / "scaffolds/transformer/uv.lock"))
    if sweep["run_ids"] and any(sweep[k] != v for k, v in checksums.items()):
        raise ValueError("Inputs differ from allocated recipes")
    if not sweep["run_ids"]:
        path.write_text(yaml.safe_dump({**sweep, **checksums}, sort_keys=False))
    existing = {}
    settings = set()
    for rid in sweep["run_ids"]:
        run = STUDY / "runs" / rid
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        if (cfg["data"]["dataset_config"]["patch"], cfg["data"]["sequence_length"]) == (patch, tokens):
            key = cfg["model"]["attention_kernel"]
            if key in existing or key not in PANELS[patch]:
                raise ValueError("Unexpected or duplicate panel entry")
            existing[key] = run
            settings.add((cfg["model"].get("attention_dot_precision", "split"),
                          cfg["train"]["gradient_checkpointing"]))
    # Never change the execution recipe halfway through an allocated panel.
    if len(settings) > 1:
        raise ValueError("Inconsistent precision or checkpointing within the patch panel")
    precision, remat = next(iter(settings), ("mixed", True))
    if gradient_checkpointing is not None:
        if settings and remat != gradient_checkpointing:
            raise ValueError("Cannot change checkpointing on an allocated panel")
        remat = gradient_checkpointing
    for i, mechanism in enumerate(PANELS[patch]):
        if mechanism in existing:
            run = existing[mechanism]
        else:
            label = mechanism if patch == 8 else f"p{patch}_{mechanism}"
            if tokens != panel_tokens(patch):
                label = f"p{patch}_t{tokens}_{mechanism}"
            config = recipe(mechanism, patch, tokens=tokens, dot_precision=precision,
                            gradient_checkpointing=remat)
            run = create_run(STUDY, config, label=label, defer_index=True)
        if "receipt" not in load_run(run):
            family = {"exp_hrms": "exponential", "softmax": "softmax"}.get(mechanism, "bea")
            update_record(run, dict(home_cluster="kennel", attention_family=family,
                                    receipt=recipe_receipt(run / "config.yaml")))
        print(i, mechanism, run.name, flush=True)
    regenerate_index(STUDY)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--patch", type=int, choices=PANELS, default=8)
    parser.add_argument("--tokens", type=int, help="Patches per series, default 16384 / patch")
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing",
                        action="store_false", default=None, help="Keep full-batch activations for a new panel")
    args = parser.parse_args()
    allocate(args.root, args.patch, tokens=args.tokens, gradient_checkpointing=args.gradient_checkpointing)
