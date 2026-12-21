"""Pair full B1 with each distinct split-variance Electricity query experiment."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import yaml

from experiments.electricity import data, prepare, prepare_horizon
from scaffolds import records
from scaffolds.transformer.configs import config_to_dict

# The 310 original query settings and 270 forecast-day settings at degree four.
# Other polynomial degrees, static coefficients, linear attention, SoS and GDN
# introduce no additional time-series conditions for the full B1 mechanism.
CONTROL_IDS_SHA256 = "473f8bf039c157617aa5463d3a4651210baf30dc74995d58aa271b0531fb7586"


@dataclass(frozen=True)
class Target:
    control_id: str
    recipe: dict

    @property
    def label(self):
        return self.recipe["train"]["wandb_run_name"]

    @property
    def keep(self):
        """Mirror the canonical seed-11 baseline and two-head base forecast policy."""
        cfg = self.recipe
        s, model = cfg["data"]["dataset_config"], cfg["model"]
        if cfg["train"]["seed"] != 11:
            return False
        if s.get("horizon_variant", "b1_base") != "b1_base":
            return False
        if "horizon_variant" in s and model["num_heads"] == 2:
            return True
        # The 8×256 four-head base forecast also serves as the standard 64-channel run.
        return (s.get("forecast_mode", "direct") == "direct" and model["qk_head_dim"] == 64
                and s.get("constant_feature", False) and s["objective"] == "all"
                and cfg["optim"]["total_steps"] == 10000
                and cfg["optim"]["learning_rate"] == (.001 if model["num_layers"] == 4 else .0001))

    def order(self):
        s = self.recipe["data"]["dataset_config"]
        return (not self.keep, "horizon_variant" not in s, self.recipe["train"]["seed"],
                self.recipe["model"]["num_heads"], s.get("horizon_variant", ""),
                s.get("forecast_mode", ""), self.label)


def recipe(control):
    """Use the forecasting builders so new B1 settings are explicit in the frozen recipe."""
    s, m, opt = control["data"]["dataset_config"], control["model"], control["optim"]
    depth, width, seed = m["num_layers"], m["hidden_size"], control["train"]["seed"]
    if (s.get("protocol") != data.SPLIT_VARIANCE or m["attention_degree"] != 4
            or m["attention_coefficient_conditioning"] != "query"):
        raise ValueError("Expected a degree-four query control with split variance")
    if "horizon_variant" in s:
        variant = s["horizon_variant"].replace("poly_", "b1_", 1)
        cfg = prepare_horizon.recipe(variant, m["num_heads"], s["forecast_mode"], seed, shape=(depth, width))
    else:
        cfg = prepare.neural("b1", s["objective"], seed, opt["learning_rate"], depth=depth, width=width,
                             customers=s["customers"], steps=opt["total_steps"], patch=s["patch"],
                             context=s["context"], customer_offset=s.get("customer_offset", 0),
                             constant_feature=s.get("constant_feature", False))
    result = config_to_dict(cfg)
    if (cfg.model.attention_b1 != "full" or cfg.model.attention_backend != "fused"
            or not cfg.model.attention_b1_learn_cutoff or cfg.model.attention_b1_cutoff != 6):
        raise ValueError("Expected fused full B1 with a learned cutoff initialized to six")
    if matched_fields(result) != matched_fields(control):
        raise ValueError(f"Time-series recipe changed for {control['train']['wandb_run_name']}")
    return result


def matched_fields(cfg):
    """Everything shared by the two mechanisms, including the forecast-day intervention."""
    settings = cfg["data"]["dataset_config"].copy()
    if "horizon_variant" in settings:
        settings["horizon_variant"] = settings["horizon_variant"].replace("poly_", "b1_", 1)
    train = {k: v for k, v in cfg["train"].items() if k not in ("workdir", "checkpoint_dir", "wandb_run_name")}
    model = {k: v for k, v in cfg["model"].items() if not k.startswith("attention_")}
    return dict(cfg, data=dict(cfg["data"], dataset_config=settings), train=train, model=model)


def distinct(targets):
    """An unconditioned direct forecast can serve both the original and horizon comparisons."""
    unique = {}
    for target in targets:
        cfg = matched_fields(target.recipe)
        s = cfg["data"]["dataset_config"]
        if s.get("horizon_variant") == "b1_base" and s["forecast_mode"] == "direct":
            for key in ("horizon_variant", "forecast_days", "forecast_layer", "day_embedding_std", "forecast_mode"):
                del s[key]
        key = json.dumps(cfg, sort_keys=True)
        if key in unique:
            previous = unique[key]
            if previous.label == target.label:
                raise ValueError(f"Repeated comparison: {target.label}")
            if "horizon_variant" in previous.recipe["data"]["dataset_config"]:
                continue
        unique[key] = target
    return sorted(unique.values(), key=Target.order)


def plan(controls):
    """Read only the frozen inputs from the canonical study, independent of training outcomes."""
    study = yaml.load((controls / "sweep.yaml").read_bytes(), Loader=yaml.CSafeLoader)
    if study["home_cluster"] != "kennel" or study["dataset"] != data.manifest():
        raise ValueError("Unexpected Electricity home cluster or dataset")
    with (controls / "runs.csv").open() as f:
        candidates = [(r["run_id"], r["label"]) for r in csv.DictReader(f)
                      if r["label"].endswith("-split-variance") and (
                          r["label"].startswith("electricity-query4-") or
                          (r["label"].startswith("electricity-horizon-") and "-poly_" in r["label"]))]
    ids = sorted(rid for rid, _ in candidates)
    if (hashlib.sha256("\n".join(ids).encode()).hexdigest() != CONTROL_IDS_SHA256
            or not set(ids) <= set(study["run_ids"])):
        raise ValueError("Expected the 580 canonical split-variance Electricity query controls")

    def pair(item):
        rid, label = item
        folder = controls / "runs" / rid
        record = records.load_run(folder)
        raw = (folder / "config.yaml").read_bytes()
        if record["label"] != label or hashlib.sha256(raw).hexdigest() != record["config"]["sha256"]:
            raise ValueError(f"Control identity or recipe changed for {rid}")
        return Target(rid, recipe(yaml.load(raw, Loader=yaml.CSafeLoader)))

    with ThreadPoolExecutor(max_workers=4) as pool:
        targets = distinct(pool.map(pair, candidates))
    counts = Counter(t.recipe["model"]["num_layers"] for t in targets)
    if (counts != {4: 351, 8: 111, 12: 112} or len({t.label for t in targets}) != 574
            or sum(t.keep for t in targets) != 8):
        raise ValueError(f"Unexpected B1 coverage: {counts}")
    return targets


def allocate(targets, path):
    """Register the new runs and write the zero-based membership indices for the Slurm launcher."""
    with path.open("x") as out:
        sweep = prepare.STUDY / "sweep.yaml"
        before = yaml.load(sweep.read_bytes(), Loader=yaml.CSafeLoader)
        if before["home_cluster"] != "kennel":
            raise ValueError("Expected the Kennel Electricity study")
        start = len(before["run_ids"])
        prepare.allocate([(t.label, t.recipe) for t in targets], dry_run=False)
        after = yaml.load(sweep.read_bytes(), Loader=yaml.CSafeLoader)
        if after["run_ids"][:start] != before["run_ids"]:
            raise ValueError("Existing Electricity membership changed")
        with (prepare.STUDY / "runs.csv").open() as f:
            labels = {row["run_id"]: row["label"] for row in csv.DictReader(f)}
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["index", "old_id", "run_id", "keep", "label"])
        for i, (t, rid) in enumerate(zip(targets, after["run_ids"][start:], strict=True), start):
            if labels[rid] != t.label:
                raise ValueError(f"Unexpected run at index {i}")
            writer.writerow([i, t.control_id, rid, int(t.keep), t.label])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=Path, required=True, help="Canonical split-variance Electricity study")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--allocate", action="store_true")
    parser.add_argument("--plan", type=Path, help="New TSV path for the scheduler")
    args = parser.parse_args()
    if args.allocate != bool(args.plan):
        parser.error("Specify --plan only with --allocate")
    targets = plan(args.controls)
    print(f"{len(targets)} matched B1 runs, {sum(t.keep for t in targets)} canonical checkpoints", flush=True)
    if args.allocate:
        allocate(targets, args.plan)


if __name__ == "__main__":
    main()
