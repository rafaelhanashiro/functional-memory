"""Fill the distinct learned-polynomial Electricity settings at degree eight."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json

import yaml

from experiments.electricity import data, prepare
from scaffolds.records import create_run, load_study, update_record
from scaffolds.records.selections import run_sources
from scaffolds.transformer.configs import config_to_dict, load_config, validate_config

SELECTION = prepare.ROOT / "results/exploratory/electricity_degree_eight/selection.yaml"
SCALES = {(4, 128): "0.87M", (8, 256): "6.9M", (12, 384): "23M"}
# Fixed source membership lets a dry run reproduce the plan after allocation.
SOURCE_COUNT = 2053
SOURCE_HASH = "4a1afc16fddb1de14853b87ae5a4774f3e16dca8d553a78d4bfee39581e632dd"


def coordinate(recipe):
    """Ignore degree, run identity and descriptive flags, retaining all scientific inputs."""
    train = {k: v for k, v in recipe["train"].items() if k not in ("wandb_run_name", "workdir", "checkpoint_dir")}
    settings = recipe["data"]["dataset_config"].copy()
    settings.setdefault("forecast_mode", "direct")
    settings.pop("linear_variant", None)
    # ContinuousTransformer.enable_horizon returns immediately for the base arm.
    if settings.get("horizon_variant") == "poly_base":
        for key in ("horizon_variant", "forecast_days", "day_embedding_std", "forecast_layer"):
            settings.pop(key)
    normalized = dict(recipe, train=train, model=dict(recipe["model"], attention_degree=8),
                      data=dict(recipe["data"], dataset_config=settings))
    return json.dumps(normalized, sort_keys=True)


def fields(recipe):
    model, train, optim = recipe["model"], recipe["train"], recipe["optim"]
    settings = recipe["data"]["dataset_config"]
    family = settings.get("horizon_variant")
    if family in (None, "poly_base"):
        family = model["attention_coefficient_conditioning"]
    shape = model["num_layers"], model["hidden_size"]
    return dict(family=family, scale=SCALES[shape], layers=shape[0], width=shape[1], heads=model["num_heads"],
                forecast_mode=settings.get("forecast_mode", "direct"), seed=train["seed"],
                rate=optim["learning_rate"], steps=optim["total_steps"], objective=settings["objective"],
                customers=settings["customers"], customer_offset=settings.get("customer_offset", 0),
                patch=settings["patch"], constant_feature=settings.get("constant_feature", False))


@dataclass
class Target:
    recipe: dict
    group: str
    controls: list = field(default_factory=list)
    existing: dict | None = None

    def order(self):
        c = fields(self.recipe)
        if self.group == "original":
            return (1, self.recipe["train"]["wandb_run_name"])
        # Interleave shapes and mechanisms for early coverage, starting with one-head residuals.
        families = (("poly_coeff", "query", "static", "poly_query") if c["layers"] == 8
                    else ("poly_query", "static", "query", "poly_coeff"))
        return (0, c["seed"], c["heads"], c["forecast_mode"] == "direct", families.index(c["family"]), c["layers"])

    def name(self):
        if self.group == "original":
            return self.recipe["train"]["wandb_run_name"]
        c = fields(self.recipe)
        return (f"electricity-degree8-l{c['layers']}d{c['width']}-{c['family']}-"
                f"{c['forecast_mode']}-h{c['heads']}-s{c['seed']}")


def plan(study):
    """Keep every historical control ID, sharing one target across equivalent comparisons."""
    ids = study["run_ids"][:SOURCE_COUNT]
    if hashlib.sha256("\n".join(ids).encode()).hexdigest() != SOURCE_HASH:
        raise ValueError("Expected the original Electricity study through the linear comparison")
    original = prepare.ROOT / "results/exploratory/electricity/selection.yaml"
    roles = {row["run_id"]: row["role"] for row in yaml.load(original.read_bytes(), Loader=yaml.CSafeLoader)["runs"]}
    groups = defaultdict(list)
    for record in study["runs"][:SOURCE_COUNT]:
        path = prepare.STUDY / "runs" / record["run_id"] / "config.yaml"
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != record["config"]["sha256"]:
            raise ValueError(f"Changed input: {path}")
        # Fixed p(s) = s has no learned orders to extend. Skip exponential, native and classical controls too.
        if yaml.load(raw, Loader=yaml.CSafeLoader).get("model", {}).get("attention_coefficients") != "learned":
            continue
        cfg = load_config(path)
        if (record["status"] not in ("complete", "numerical_failure")
                or cfg.model.attention_degree not in (1, 2, 4, 8)
                or (cfg.model.attention_degree == 8 and record["status"] != "complete")):
            raise ValueError(f"Unexpected source: {path}")
        settings = cfg.data.dataset_config
        group = "modern" if "linear_variant" in settings or "horizon_variant" in settings else "original"
        role = dict(run_id=record["run_id"], label=record["label"], degree=cfg.model.attention_degree, group=group)
        role["source_role"] = roles[record["run_id"]] if group == "original" else "modern"
        cfg.model.attention_degree = 8
        validate_config(cfg)
        recipe = config_to_dict(cfg)
        groups[coordinate(recipe)].append((role, recipe))

    targets = []
    for sources in groups.values():
        controls = [row for row, _ in sources if row["degree"] < 8]
        existing = [row for row, _ in sources if row["degree"] == 8]
        if len(existing) > 1 or not controls:
            raise ValueError(f"Ambiguous degree-eight pairing: {existing}")
        # Prefer explicit day/mode metadata for targets shared with the original grid.
        role, recipe = max(sources, key=lambda item: (item[0]["group"] == "modern", item[0]["degree"]))
        target = Target(recipe, role["group"], controls, existing[0] if existing else None)
        if not existing:
            if target.group == "modern":
                if "linear_variant" in recipe["data"]["dataset_config"]:
                    recipe["data"]["dataset_config"]["linear_variant"] = "static8"
                recipe["train"]["wandb_run_name"] = target.name()
            else:
                family = fields(recipe)["family"]
                recipe["train"]["wandb_run_name"] = role["label"].replace(f"{family}4-", f"{family}8-", 1)
        targets.append(target)

    counts = Counter((t.group, bool(t.existing)) for t in targets)
    expected = {("modern", False): 354, ("modern", True): 6, ("original", False): 384, ("original", True): 80}
    if counts != expected or sum(len(t.controls) for t in targets) != 1040:
        raise ValueError(f"Unexpected degree-eight coverage: {counts}")
    names = {t.name() for t in targets if not t.existing}
    if len(names) != 738 or names.intersection(r["label"] for r in study["runs"][:SOURCE_COUNT]):
        raise ValueError("Overlapping degree-eight run names")
    return sorted(targets, key=Target.order)


def allocate(study, targets):
    if SELECTION.exists() or len(study["run_ids"]) != SOURCE_COUNT:
        raise ValueError("Expected an unallocated sweep and no prior degree-eight selection")
    runs, rows = {}, []
    for target in targets:
        if target.existing:
            target_id, label, role = target.existing["run_id"], target.existing["label"], "reused"
        else:
            label, role = target.name(), "new"
            run = create_run(prepare.STUDY, target.recipe, label, defer_index=True)
            update_record(run, {"home_cluster": study["home_cluster"], "seed": target.recipe["train"]["seed"]})
            runs[run] = target.recipe
            target_id = run.name
            print(target_id, flush=True)
        settings = fields(target.recipe)
        rows.append(dict(study="electricity", run_id=target_id, label=label, role=role, target_id=target_id,
                         group=target.group, degree=8, **settings))
        for control in target.controls:
            rows.append(dict(study="electricity", role="control", target_id=target_id, **control, **settings))
    for row in rows:
        row["sources"] = run_sources(prepare.ROOT, "electricity", row["run_id"])
    analysis = dict(panel="unseen_336", metric="mse", checkpoint="minimum val_mse, earliest tie",
                    resamples=10000, bootstrap_seed=20261214, matching="same rate, seeds, heads and recipe")
    selection = dict(study="experiments/electricity", analysis=analysis, runs=rows)
    SELECTION.parent.mkdir(parents=True, exist_ok=True)
    SELECTION.write_text(yaml.safe_dump(selection, sort_keys=False))
    prepare.fill_receipts(runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--allocate", action="store_true")
    args = parser.parse_args()
    study = load_study(prepare.STUDY)
    lock = prepare.ROOT / "scaffolds/transformer/uv.lock"
    if (study["dataset"] != data.manifest()
            or study["dependency_lock_sha256"] != hashlib.sha256(lock.read_bytes()).hexdigest()):
        raise ValueError("Study dataset or dependency lock changed")
    targets = plan(study)
    if args.allocate:
        allocate(study, targets)
    else:
        new = [t for t in targets if not t.existing]
        print(f"{len(targets)} targets, {len(new)} new, {len(targets)-len(new)} reused, "
              f"{sum(len(t.controls) for t in targets)} lower-degree controls")
        print("New runs by group and scale:", Counter((t.group, fields(t.recipe)["scale"]) for t in new))
        print("First six new runs:", *(t.name() for t in new[:6]), sep="\n")


if __name__ == "__main__":
    main()
