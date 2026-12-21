"""Complete the applicable split-variance comparisons using frozen query controls."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path

import yaml

from experiments.electricity import b1, linear, native_recipe, prepare, prepare_horizon
from scaffolds import records
from scaffolds.transformer.configs import config_to_dict, validate_config


EXPECTED = {"gdn": 304, "softmax": 264, "linear": 394, "exp": 144, "sos4": 304, "sos8": 304}


@dataclass(frozen=True)
class Target:
    family: str
    control_id: str
    recipe: dict

    @property
    def label(self):
        return self.recipe["train"]["wandb_run_name"]

    @property
    def keep(self):
        """Seed-11 two-head base forecasts and the remaining standard six-head baselines."""
        cfg = self.recipe
        if cfg["train"]["seed"] != 11:
            return False
        s, m = cfg["data"]["dataset_config"], cfg["model"]
        if "horizon_variant" in s:
            return s["horizon_variant"] == "softmax_base" and m["num_heads"] == 2
        return (m["num_heads"] == 6 and s["objective"] == "all" and s.get("constant_feature", False)
                and cfg["optim"]["total_steps"] == 10000 and cfg["optim"]["learning_rate"] == .0001)


def early(family, control):
    """Preserve every data, supervision and optimization axis of the control."""
    s, m, opt = control["data"]["dataset_config"], control["model"], control["optim"]
    if family == "gdn":
        return native_recipe.early_recipe(control)
    variant = {"sos4": "query", "sos8": "query", "linear": "static", "exp": "exp"}[family]
    cfg = prepare.neural(
        variant, s["objective"], control["train"]["seed"], opt["learning_rate"],
        depth=m["num_layers"], width=m["hidden_size"], customers=s["customers"],
        degree={"sos8": 8, "linear": 1}.get(family, 4), steps=opt["total_steps"],
        patch=s["patch"], context=s["context"], customer_offset=s.get("customer_offset", 0),
        constant_feature=s.get("constant_feature", False),
    )
    if family == "linear":
        cfg = linear.fixed(cfg)
    elif family in ("sos4", "sos8"):
        cfg.model = replace(cfg.model, attention_score_transform="softplus",
                            attention_score_prefactor="exp", attention_coefficient_parameterization="sum_of_squares",
                            attention_coefficient_scale="none", attention_coefficient_amplitude_scale="none")
    cfg.train.wandb_run_name = control["train"]["wandb_run_name"].replace("-query4-", f"-{family}-", 1)
    validate_config(cfg)
    return config_to_dict(cfg)


def additions(control_id, control):
    """The distinct B1 plan assigns all six overlaps to the forecast-day panel."""
    s, m = control["data"]["dataset_config"], control["model"]
    day = s.get("horizon_variant")
    if day is None:
        for family in ("gdn", "linear", "sos4", "sos8"):
            yield Target(family, control_id, early(family, control))
        if s.get("customer_offset", 0):
            yield Target("exp", control_id, early("exp", control))
        return
    seed, mode, heads = control["train"]["seed"], s["forecast_mode"], m["num_heads"]
    shape = (m["num_layers"], m["hidden_size"])
    overlap = (day == "poly_base" and mode == "direct" and seed in (11, 23, 37)
               and (shape, heads) in (((4, 128), 2), ((8, 256), 4)))
    if not overlap:
        variant = {"poly_base": "softmax_base", "poly_query": "softmax_query",
                   "poly_coeff": "softmax_temp"}[day]
        cfg = prepare_horizon.recipe(variant, heads, mode, seed, shape=shape)
        yield Target("softmax", control_id, config_to_dict(cfg))
    if day == "poly_query":
        cfg = prepare_horizon.recipe("linear_query", heads, mode, seed, shape=shape)
        yield Target("linear", control_id, config_to_dict(cfg))


def check_match(target, control):
    cfg = target.recipe
    a, b = control["data"], cfg["data"]
    if (a["batch_size"] != b["batch_size"] or a["sequence_length"] != b["sequence_length"]
            or control["train"]["seed"] != cfg["train"]["seed"]
            or control["model"]["num_heads"] != cfg["model"]["num_heads"]):
        raise ValueError(f"Changed seed, batch, sequence or heads for {target.label}")
    for key in ("context", "patch", "horizon", "customers", "customer_offset", "constant_feature",
                "objective", "protocol", "selection_context", "scale", "ridge"):
        if a["dataset_config"].get(key) != b["dataset_config"].get(key):
            raise ValueError(f"Changed {key} for {target.label}")
    if a["dataset_config"].get("forecast_mode", "direct") != b["dataset_config"].get("forecast_mode", "direct"):
        raise ValueError(f"Changed forecast mode for {target.label}")
    for key in ("learning_rate", "total_steps", "warmup_steps", "weight_decay", "grad_clip_norm"):
        if control["optim"][key] != cfg["optim"][key]:
            raise ValueError(f"Changed optimizer setting {key} for {target.label}")


def plan(controls):
    # b1.plan pins all 580 input IDs, checks recipe hashes and deduplicates six direct forecasts.
    targets = []
    for pair in b1.plan(controls):
        run = controls / "runs" / pair.control_id
        raw = (run / "config.yaml").read_bytes()
        if hashlib.sha256(raw).hexdigest() != records.load_run(run)["config"]["sha256"]:
            raise ValueError(f"Changed input {run}")
        control = yaml.load(raw, Loader=yaml.CSafeLoader)
        for t in additions(pair.control_id, control):
            check_match(t, control)
            targets.append(t)
    counts = Counter(t.family for t in targets)
    with (controls / "runs.csv").open() as f:
        existing = {row["label"] for row in csv.DictReader(f)}
    labels = {t.label for t in targets}
    if (counts != EXPECTED or len(labels) != len(targets) or labels & existing
            or len({(t.family, t.control_id) for t in targets}) != len(targets)
            or sum(t.keep for t in targets) != 9):
        raise ValueError(f"Unexpected overlap, retention or coverage: {counts}, {labels & existing}")
    return sorted(targets, key=lambda t: (t.family != "gdn", not t.keep, t.recipe["train"]["seed"],
                                           t.recipe["optim"]["total_steps"], t.family, t.label))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--allocate", action="store_true")
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    if args.allocate != bool(args.plan):
        parser.error("Use --plan only with --allocate")
    targets = plan(args.controls)
    print(Counter(t.family for t in targets), "keep", sum(t.keep for t in targets), flush=True)
    if args.allocate:
        b1.allocate(targets, args.plan)


if __name__ == "__main__":
    main()
