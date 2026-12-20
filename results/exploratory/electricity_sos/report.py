"""Paired Electricity forecasts with a softplus-input SoS core and exponential prefactor."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
from pathlib import Path

import numpy as np
import yaml

from experiments.electricity.degree_eight import SCALES, coordinate, fields
from results.exploratory.electricity_degree_eight import report as paired
from scaffolds.records.selections import run_sources, verify_pinned_runs
from scaffolds.transformer.configs import config_to_dict, load_config

HERE = Path(__file__).resolve().parent
SELECTION = HERE / "selection.yaml"
STUDY = paired.STUDY
DEGREES = (4, 8)
MODES = ("direct", "residual")
# Name the last-layer input that sees the forecast day, separately from query conditioning.
DAYS = {"query": "base", "poly_query": "query", "poly_coeff": "coeff"}
EXP = {"base": "exp_base", "query": "exp_query", "coeff": "exp_temp"}
KERNEL = dict(attention_coefficient_parameterization="sum_of_squares",
              attention_coefficient_scale="none", attention_coefficient_amplitude_scale="none",
              attention_score_transform="softplus", attention_score_prefactor="exp")
PLAN = dict(**paired.PLAN, kernel=KERNEL, degrees=list(DEGREES), modes=list(MODES),
            heads=list(paired.HEADS), seeds=list(paired.SEEDS), exponential_controls=EXP,
            contrasts="SoS minus same-degree polynomial, exponential and GDN, SoS 8 minus 4, day conditioning")
CELLS = list(product(SCALES.values(), MODES, paired.HEADS, paired.SEEDS))


def polynomial(role, degree, family):
    return f"{role}{degree}_{DAYS[family]}"


def poly_entry(rid, role, sources, cfg):
    info = fields(cfg)
    degree = cfg["model"]["attention_degree"]
    return dict(study="electricity", run_id=rid, label=cfg["train"]["wandb_run_name"],
                role=polynomial(role, degree, info["family"]), degree=degree, **info, sources=sources)


def controls():
    """The earlier studies pin specific controls, including six reused degree-eight runs."""
    for e in paired.load(paired.HERE / "selection.yaml")["runs"]:
        if e["group"] == "modern" and e["family"] in DAYS and e["degree"] in DEGREES:
            keys = ("study", "run_id", "label", "degree", "layers", "width", "heads", "seed", *paired.GROUP, "sources")
            yield dict(role=polynomial("poly", e["degree"], e["family"]), **{k: e[k] for k in keys})
    for (variant, *_), e in paired.baselines().items():
        if variant in (*EXP.values(), "gdn"):
            yield dict(e, role=variant)


def select():
    if SELECTION.exists():
        raise FileExistsError("Existing selection. Use scaffolds.records refresh to update pins.")
    ids = paired.load(STUDY / "sweep.yaml")["run_ids"][2791:3331]
    if len(ids) != 540:
        raise ValueError("Expected 540 allocated SoS runs")
    entries = list(controls())
    for rid in ids:
        cfg = paired.load(STUDY / "runs" / rid / "config.yaml")
        entries.append(poly_entry(rid, "sos", run_sources(paired.ROOT, "electricity", rid), cfg))
    check(entries)
    selection = dict(study="experiments/electricity", analysis=PLAN, runs=entries)
    with SELECTION.open("x") as stream:
        yaml.safe_dump(selection, stream, sort_keys=False)
    print(f"Pinned 540 SoS forecasts and {len(entries) - 540} controls in {SELECTION}")


def check(entries):
    roles = [polynomial(r, d, f) for r, d, f in product(("poly", "sos"), DEGREES, DAYS)]
    roles.extend([*EXP.values(), "gdn"])
    lookup = {(e["role"], paired.key(e)): e for e in entries}
    if (len(lookup) != len(entries) or set(lookup) != set(product(roles, CELLS))
            or len({e["run_id"] for e in entries}) != len(entries)
            or {e["study"] for e in entries} != {"electricity"}):
        raise ValueError("Expected exactly one Electricity run per model, scale, mode, head count and seed")
    # Read small files concurrently on the shared filesystem.
    with ThreadPoolExecutor(max_workers=6) as workers:
        list(workers.map(lambda e: verify_pinned_runs(paired.ROOT, [e]), entries))
    for e in entries:
        if e["rate"] != (.001 if e["scale"] == "0.87M" else .0001):
            raise ValueError(f"Unexpected learning rate for {e['run_id']}")
        if e["role"] in (*EXP.values(), "gdn") and e["role"] != e["variant"]:
            raise ValueError(f"Wrong baseline role for {e['run_id']}")
        if not e["role"].startswith("sos"):
            continue
        b = lookup[polynomial("poly", e["degree"], e["family"]), paired.key(e)]
        a_cfg, b_cfg = [config_to_dict(load_config(STUDY / "runs" / x["run_id"] / "config.yaml"))
                        for x in (e, b)]
        for entry, cfg, role in ((e, a_cfg, "sos"), (b, b_cfg, "poly")):
            actual = poly_entry(entry["run_id"], role, entry["sources"], cfg)
            if any(actual[k] != entry[k] for k in actual):
                raise ValueError(f"Recipe disagrees with selection for {entry['run_id']}")
        if (b_cfg["model"]["attention_coefficient_parameterization"] != "direct"
                or a_cfg["model"]["initialization"] != "transformer_reference"
                or a_cfg["model"]["attention_coefficient_conditioning"] != "query"
                or a_cfg["model"]["attention_coefficient_activation"] != "tanh"
                or a_cfg["model"]["attention_coefficient_input_power"] != 0
                or e["degree"] != b["degree"]):
            raise ValueError(f"Unexpected query polynomial for {e['run_id']}")
        # Resolve defaults, then ignore only run identity and inactive descriptive settings.
        b_cfg["model"].update(KERNEL)
        if coordinate(a_cfg) != coordinate(b_cfg):
            raise ValueError(f"Unmatched SoS and polynomial recipes {e['run_id']} and {b['run_id']}")
    return lookup


def contrasts():
    for d, day in product(DEGREES, DAYS.values()):
        a = f"sos{d}_{day}"
        yield a, f"poly{d}_{day}"
        yield a, EXP[day]
        yield a, "gdn"
        if d == 8:
            yield a, f"sos4_{day}"
        if day == "query":
            yield a, f"sos{d}_base"
        if day == "coeff":
            yield a, f"sos{d}_query"


def summary(lookup, scores, failures, scale, mode, heads, a, b):
    counts = paired.HEADS if heads == "all" else (heads,)
    seeds = paired.SEEDS
    cells = list(product([scale], [mode], counts, seeds))
    x, y = [[lookup[role, k]["run_id"] for k in cells] for role in (a, b)]
    failed = [f"{r}@{failures[r]}" for r in x + y if r in failures]
    row = dict(scale=scale, forecast_mode=mode, heads=heads, model=a, control=b,
               pairs=len(cells), seeds=" ".join(map(str, seeds)), status="incomplete" if failed else "complete",
               failures=" ".join(failed), model_ids=" ".join(x), control_ids=" ".join(y))
    if failed:
        return row

    def mean(ids, field):
        values = np.stack([scores[r][field] for r in ids])
        return values.reshape(len(counts), len(seeds), -1).mean(0)

    left, right = mean(x, 0), mean(y, 0)
    diff = left - right
    lo, hi = np.quantile(paired.weights(len(seeds)) @ diff.ravel(), [.025, .975])
    row.update(mse=left.mean(), mse_control=right.mean(), delta_mse=diff.mean(),
               percent=100 * (left.mean() / right.mean() - 1), lo=lo, hi=hi,
               wins_seeds=int((diff.mean(1) < 0).sum()), wins_customers=int((diff.mean(0) < 0).sum()))
    for day, (first, second) in enumerate(zip(mean(x, 1).mean(0), mean(y, 1).mean(0)), 1):
        row.update({f"mse_day{day}": first, f"control_day{day}": second, f"delta_day{day}": first - second})
    return row


def report():
    selection = paired.load(SELECTION)
    if selection["analysis"] != PLAN or selection["study"] != "experiments/electricity":
        raise ValueError("Unexpected selection or analysis settings")
    entries = selection["runs"]
    lookup = check(entries)
    customers = sorted(paired.load(STUDY / "sweep.yaml")["dataset"]["unseen"])
    if len(set(customers)) != 40:
        raise ValueError("Expected 40 unseen customers")
    failures = {}
    scores = {e["run_id"]: paired.score(e, customers, failures) for e in entries}
    for table, counts in (("pooled", ["all"]), ("heads", paired.HEADS)):
        rows = [summary(lookup, scores, failures, scale, mode, h, *pair)
                for scale, mode, h, pair in product(SCALES.values(), MODES, counts, contrasts())]
        with (HERE / f"{table}.csv").open("w", newline="") as stream:
            fields = dict.fromkeys(k for row in rows for k in row)
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: f"{v:.10g}" if isinstance(v, (float, np.floating)) else v for k, v in row.items()})
        print(table, Counter(row["status"] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select", action="store_true", help="Pin the original allocation and its existing controls")
    if parser.parse_args().select:
        select()
    else:
        report()
