"""Allocate the matched six-model comparison only against explicitly prepared datasets."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from scaffolds.records import (create_run, load_run, recipe_receipt, regenerate_index, update_record)
from scaffolds.transformer.data.lotsa import BatchSampler, digest, names
from scaffolds.transformer.models.architectures.patch_decoder import Decoder

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
MODELS = ("softmax", "tpa_geom", "tpa_l1", "mos", "exp_hrms", "tpa_l2")


def recipe(mechanism):
    cfg = Decoder(mechanism)
    basis = mechanism.startswith("tpa") or mechanism == "mos"
    output_rms = mechanism == "exp_hrms"
    model = dict(
        attention_mechanism="dot_product", attention_kernel=mechanism,
        num_layers=cfg.layers, hidden_size=cfg.width, num_heads=cfg.heads, qk_head_dim=64,
        value_head_dim=64, intermediate_size=3*cfg.width, max_seq_len=2048,
        initialization="transformer_reference", qk_norm=True, qk_norm_type="rms_norm",
        qk_norm_sharing="per_layer", qk_norm_initial_scale=None, qk_norm_head_scale=True,
        qk_norm_head_scale_initial=cfg.scale, rms_norm_eps=1e-6, rope_theta=10000.,
        attention_normalization={"tpa_l2":"l2", "tpa_geom":"geometric_l1_l2",
                                 "exp_hrms":"none"}.get(mechanism, "l1"),
        attention_output_scaling="head_rms_norm" if output_rms else "none",
        attention_head_rms_prescale="max_abs" if output_rms else "none",
        attention_exp_shift="row_max" if output_rms else "none",
        attention_score_transform="compact_relu" if mechanism.startswith("tpa") else "exp",
        attention_backend="fused")
    if basis:
        model.update(attention_coefficient_orders=[8, 1], attention_coefficients="learned",
                     attention_coefficient_sharing="per_head", attention_coefficient_conditioning="query",
                     attention_coefficient_readout="affine", attention_coefficient_activation="identity",
                     attention_coefficient_initialization="degree8_only",
                     attention_coefficient_readout_scale=cfg.width**-.5,
                     attention_coefficient_input_source="post_rmsnorm", attention_coefficient_kernel_weight_decay=True,
                     attention_degree=8, radius=1.)
    if mechanism == "tpa_geom":
        model.update(alpha="sigmoid(4*theta)", theta_initial=0.)
    return dict(
        experiment_kind="zero_shot_forecast", model=model,
        data=dict(source="lotsa_synthetic", batch_size=32, sequence_length=2048,
                  dataset_config=dict(context=16384, patch=cfg.patch, horizon=cfg.horizon,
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
                   config["train"]["gradient_checkpointing"])


def identities(root):
    return {name: digest(root / name / "manifest.json") for name in ("lotsa", "gift_eval")}


def allocate(root):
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
    for i, mechanism in enumerate(MODELS):
        if i < len(sweep["run_ids"]):
            run = STUDY / "runs" / sweep["run_ids"][i]
            if load_run(run)["label"] != mechanism:
                raise ValueError("Unexpected sweep order")
        else:
            run = create_run(STUDY, recipe(mechanism), label=mechanism, defer_index=True)
        if "receipt" not in load_run(run):
            family = {"exp_hrms": "exponential", "softmax": "softmax"}.get(mechanism, "bea")
            update_record(run, dict(home_cluster="kennel", attention_family=family,
                                    receipt=recipe_receipt(run / "config.yaml")))
        print(i, mechanism, run.name, flush=True)
    regenerate_index(STUDY)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    allocate(parser.parse_args().root)
