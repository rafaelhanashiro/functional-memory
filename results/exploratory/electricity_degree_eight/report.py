"""Compare degree eight with matched lower degrees and existing Electricity baselines."""
from collections import Counter, defaultdict
import csv
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

import numpy as np
import yaml

from experiments.electricity.degree_eight import SCALES, coordinate, fields
from scaffolds.records.selections import verify_pinned_runs
from scaffolds.transformer.configs import config_to_dict, load_config

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDY = ROOT / "experiments/electricity"
PLAN = dict(panel="unseen_336", metric="mse", checkpoint="minimum val_mse, earliest tie",
            resamples=10000, bootstrap_seed=20261214, matching="same rate, seeds, heads and recipe")
BASELINES = {"query": ("exp_base", "linear", "gdn"), "static": ("exp_base", "linear", "gdn"),
             "poly_query": ("exp_query",), "poly_coeff": ("exp_temp",)}
SOURCES = {"electricity_linear/selection.yaml": ("exp_base", "linear", "gdn"),
           "electricity_horizon/selection.yaml": ("exp_query", "exp_temp"),
           "electricity_horizon/selection_scaled.yaml": ("exp_query", "exp_temp")}
DEGREES = {"query": [1, 2, 4], "static": [1], "poly_query": [4], "poly_coeff": [4]}
HEADS, SEEDS = (1, 2, 4), (11, 23, 37, 53, 71)
SEED_SETS = {"modern": SEEDS, "replication": (41, 53, 67, 79, 83, 97),
             "confirmation": (101, 103, 107, 109, 113, 127, 131)}
GROUP = ("scale", "forecast_mode", "family", "rate", "steps", "objective", "customers",
         "customer_offset", "patch", "constant_feature")


def load(path):
    return yaml.load(path.read_bytes(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def read(path):
    return json.loads(path.read_text())


def key(e):
    return e["scale"], e["forecast_mode"], e["heads"], e["seed"]


def baselines():
    """The horizon selections encode the small shape implicitly. GDN uses a matched size."""
    controls = {}
    for source, variants in SOURCES.items():
        for e in load(HERE.parent / source)["runs"]:
            variant = e["variant"]
            if variant not in variants:
                continue
            if "scale" not in e:
                e["scale"] = SCALES[e.get("layers", 4), e.get("width", 128)]
            k = (variant, *key(e))
            if k in controls:
                raise ValueError(f"Duplicate baseline {k}")
            controls[k] = e
    return controls


def comparisons(entries, controls):
    targets = {e["run_id"]: e for e in entries if e["role"] in ("new", "reused")}
    expected = set(product(SCALES.values(), ("direct", "residual"), HEADS, SEEDS))
    modern = [e for e in targets.values() if e["group"] == "modern"]
    if (Counter(e["role"] for e in entries) != {"control": 1040, "new": 738, "reused": 86}
            or len(modern) != 360 or {(e["family"], key(e)) for e in modern} != set(product(DEGREES, expected))
            or len(controls) != 450 or any(e["degree"] != 8 or e["target_id"] != i for i, e in targets.items())):
        raise ValueError("Unexpected Electricity grid")

    # Check all scientific settings, including defaults omitted by older recipes.
    recipes = {}
    for e in entries:
        rid = e["run_id"]
        cfg = config_to_dict(load_config(STUDY / "runs" / rid / "config.yaml"))
        if (cfg["model"]["initialization"] != "transformer_reference"
                or cfg["model"]["attention_coefficients"] != "learned"
                or cfg["model"]["attention_degree"] != e["degree"] or not fields(cfg).items() <= e.items()):
            raise ValueError(f"Recipe mismatch for {rid}")
        recipes[rid] = coordinate(cfg)

    covered = defaultdict(list)
    groups = defaultdict(list)

    def add(table, a, b, label, role):
        settings = tuple(a[k] for k in GROUP)
        for h in ([a["heads"]] if table == "original" else ["all", a["heads"]]):
            groups[table, role, label, h, settings].append((a, b))

    for b in entries:
        if b["role"] == "control":
            a = targets[b["target_id"]]
            if b["degree"] not in (1, 2, 4) or recipes[a["run_id"]] != recipes[b["run_id"]]:
                raise ValueError(f"Unmatched degree comparison for {b['run_id']}")
            covered[a["run_id"]].append((b["group"], b["degree"]))
            add(b["group"], a, b, f"degree{b['degree']}", b["source_role"])
    if set(covered) != set(targets):
        raise ValueError("A degree-eight run has no lower-degree counterpart")
    for a in modern:
        if sorted(d for g, d in covered[a["run_id"]] if g == "modern") != DEGREES[a["family"]]:
            raise ValueError(f"Incomplete degree comparison for {a['run_id']}")
        for variant in BASELINES[a["family"]]:
            b = controls[variant, *key(a)]
            if b["rate"] != a["rate"]:
                raise ValueError(f"Unmatched rate for {b['run_id']}")
            add("baselines", a, b, variant, "modern")
    return groups


def score(e, customers, failures):
    rid = e["run_id"]
    run = STUDY / "runs" / rid
    record = read(run / "record.json")
    if record["run_id"] != rid or record["config"]["sha256"] != e["sources"]["config.yaml"]["sha256"]:
        raise ValueError(f"Invalid record for {rid}")
    if record["status"] == "numerical_failure":
        path, = run.glob("numerical_failure_step_*.json")
        failure = read(path)
        failures[rid] = failure["step"]
        print(rid, record["status"], failure["step"], failure["reason"])
        return None
    if record["status"] != "complete":
        raise ValueError(f"{rid} is {record['status']}. Wait for all runs before regenerating tables.")
    c = read(run / "completion.json")
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    best = min(rows, key=lambda r: r["val_mse"])
    chosen = read(run / "best_validation.json")
    budget = e.get("steps", 10000)
    interval = 500 if budget == 10000 else 1000
    if (c["status"] != "complete" or c["step"] != c["budget"] or c["step"] != budget
            or [r["step"] for r in rows] != list(range(interval, budget + 1, interval))
            or rows[-1]["val_mse"] != c["val_mse"] or chosen["selection_rule"] != PLAN["checkpoint"]
            or (best["step"], best["val_mse"]) != (chosen["step"], chosen["val_mse"])
            or (best["step"], best["val_mse"]) != (c["best_step"], c["best_val_mse"])
            or c["seed"] != e["seed"] or c["peak_rate"] != e["rate"] or c.get("heads", e["heads"]) != e["heads"]
            or c.get("forecast_mode", "direct") != e["forecast_mode"]):
        raise ValueError(f"Checkpoint or completion mismatch for {rid}")
    if "variant" in e:
        shape = c.get("comparison_layers", c["layers"]), c.get("comparison_width", c["width"])
        if (SCALES[shape] != e["scale"] or c.get("horizon_variant", c.get("linear_variant")) != e["variant"]
                or c["objective"] != "all" or c["customers"] != 241 or c["patch"] != 8 or not c["constant_feature"]):
            raise ValueError(f"Baseline mismatch for {rid}")
    elif c["degree"] != e["degree"]:
        raise ValueError(f"Unexpected degree for {rid}")
    panel = c["scores"][PLAN["panel"]]
    values = np.array([panel["mse_by_customer"][name] for name in customers])
    # Older completions have lead totals but no customer-by-day breakdown.
    days = np.reshape(panel["mse_by_lead"], (4, 24)).mean(1)
    if (panel["windows"] != 3600 or set(panel["mse_by_customer"]) != set(customers)
            or not np.isfinite(values).all() or np.min(values) < 0):
        raise ValueError(f"Invalid held-out panel for {rid}")
    np.testing.assert_allclose(values.mean(), [days.mean(), panel["mse"], c["test_mse"]])
    return values, days


@lru_cache(maxsize=None)
def weights(n):
    rng = np.random.default_rng(PLAN["bootstrap_seed"])
    a, b = (rng.multinomial(k, np.full(k, 1 / k), PLAN["resamples"]) for k in (n, 40))
    return (a[:, :, None] * b[:, None, :]).reshape(len(a), -1) / (n * 40)


def summary(group, pairs, scores, failures):
    table, role, control, heads, settings = group
    pairs = sorted(pairs, key=lambda p: (p[0]["seed"], p[0]["heads"]))
    seeds = SEED_SETS.get(role, (11, 23, 37))
    counts = HEADS if heads == "all" else (heads,)
    if [(a["seed"], a["heads"]) for a, _ in pairs] != list(product(seeds, counts)):
        raise ValueError(f"Duplicate or missing pair in {group}")
    sides = [[e["run_id"] for e in column] for column in zip(*pairs)]
    failed = [f"{rid}@{failures[rid]}" for side in sides for rid in side if rid in failures]
    row = dict(zip(GROUP, settings, strict=True), source_role=role, heads=heads, control=control,
               seeds=" ".join(map(str, seeds)), pairs=len(pairs), status="incomplete" if failed else "complete",
               failures=" ".join(failed), degree8_ids=" ".join(sides[0]), control_ids=" ".join(sides[1]))
    if failed:
        return row

    # Average the same heads within each seed before resampling seeds and customers.
    def mean(side, field):
        return np.stack([scores[rid][field] for rid in side]).reshape(len(seeds), len(counts), -1).mean(1)

    a, b = (mean(side, 0) for side in sides)
    delta = a - b
    lo, hi = np.quantile(weights(len(seeds)) @ delta.ravel(), [.025, .975])
    row.update(mse_degree8=a.mean(), mse_control=b.mean(), delta_mse=delta.mean(), lo=lo, hi=hi,
               percent=100 * (a.mean() / b.mean() - 1), wins_seeds=int((delta.mean(1) < 0).sum()),
               wins_customers=int((delta.mean(0) < 0).sum()))
    days = (mean(sides[0], 1) - mean(sides[1], 1)).mean(0)
    row.update({f"delta_day{j}": v for j, v in enumerate(days, 1)})
    return row


def main():
    selection = load(HERE / "selection.yaml")
    if selection["analysis"] != PLAN or selection["study"] != "experiments/electricity":
        raise ValueError("Unexpected selection or analysis settings")
    entries, controls = selection["runs"], baselines()
    runs = entries + list(controls.values())
    customers = sorted(load(STUDY / "sweep.yaml")["dataset"]["unseen"])
    if (len({e["run_id"] for e in runs}) != len(runs) or {e["study"] for e in runs} != {"electricity"}
            or len(customers) != 40):
        raise ValueError("Expected unique Electricity runs and 40 unseen customers")
    verify_pinned_runs(ROOT, runs)
    groups = comparisons(entries, controls)
    failures = {}
    scores = {e["run_id"]: score(e, customers, failures) for e in runs}
    tables = defaultdict(list)
    for group, pairs in groups.items():
        tables[group[0]].append(summary(group, pairs, scores, failures))
    for table, rows in tables.items():
        with (HERE / f"{table}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=dict.fromkeys(k for r in rows for k in r), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: f"{v:.10g}" if isinstance(v, (float, np.floating)) else v for k, v in row.items()})
        print(table, Counter(r["status"] for r in rows))


if __name__ == "__main__":
    main()
