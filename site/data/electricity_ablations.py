"""Pinned direct Electricity ablations for time_series.py."""

import csv
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

from cells import bold_lowest, number, text
from electricity_runs import DEGREE_LABELS, RATES, SEEDS, SIZE_SEEDS, SIZES, TPA, check_tpa

PRIMARY = SEEDS[:3]
REPLICATION = (41, 53, 67, 79, 83, 97)
EXTENDED = SIZE_SEEDS[12]
OFFSETS = (0, 32, 64, 96, 128, 160, 192)
RATES_TESTED = (0.001, 0.0001)
OFFSET_MODELS = ("softmax", "exp", "linear", "gdn", "query4", "query8", "sos4", "sos8", *TPA)
MODELS = (*OFFSET_MODELS, "static4", "static8")
LABELS = {"softmax": "Softmax", "exp": "Exp", "linear": "Fixed linear", "gdn": "GDN",
          "affine": "Affine", **DEGREE_LABELS, **TPA}
for degree in (1, 2, 4, 8):
    LABELS[f"static{degree}"] = f"Static (<var>m</var> = {degree})"
for degree in (1, 2):
    LABELS[f"query{degree}"] = f"Query (<var>m</var> = {degree})"


def read_score(roots, run_id, key, expected):
    """Validate one seed and pin its scientific files, including incomplete outcomes."""
    model, layers, heads, obj, rate, constant, customers, offset, patch, steps, repeat, seed = key
    folder = next((root / run_id for root in roots if (root / run_id / "record.json").is_file()), None)
    if folder is None:
        raise FileNotFoundError(f"Missing Electricity ablation {run_id}")
    rec = json.loads((folder / "record.json").read_bytes())

    def check(value, what):
        if not value:
            raise ValueError(f"{run_id} failed ablation check for {what}")

    cfg = (folder / "config.yaml").read_bytes()
    digest = hashlib.sha256(cfg)
    check(rec["run_id"] == run_id and rec["seed"] == seed and digest.hexdigest() == rec["config"]["sha256"],
          "identity and configuration")
    lines = {line.strip() for line in cfg.decode().splitlines()}
    check_tpa(model, lines, rec)
    depth = 16 if model == "gdn" and layers == 12 else layers
    fields = {"context": 336, "horizon": 96, "patch": patch, "customers": customers, "total_steps": steps,
              "objective": obj, "learning_rate": rate, "num_heads": heads, "num_layers": depth, "seed": seed,
              "protocol": "split_variance"}
    check({f"{k}: {v}" for k, v in fields.items()} <= lines and "forecast_mode: residual" not in lines
          and ("constant_feature: true" in lines) == bool(constant)
          and next((int(s.split()[1]) for s in lines if s.startswith("customer_offset:")), 0) == offset,
          "direct forecast recipe")
    check(rec["status"] == {"C": "complete", "N": "numerical_failure", "I": "failed"}[expected], "outcome")
    metrics = folder / "metrics.jsonl"
    if expected != "C":
        if expected == "N":
            failure = rec["numerical_failure"]
            evidence = (folder / f"numerical_failure_step_{failure['step']}.json").read_bytes()
            check(json.loads(evidence) == failure, "numerical evidence")
            digest.update(evidence)
        else:
            check(not rec.get("numerical_failure"), "operational failure")
            digest.update(rec["status"].encode())
        if metrics.exists():
            digest.update(metrics.read_bytes())
        return expected, digest.digest()

    report = (folder / "completion.json").read_bytes()
    history = metrics.read_bytes()
    check(hashlib.sha256(report).hexdigest() == rec["completion"]["sha256"]
          and hashlib.sha256(history).hexdigest() == rec["metrics"]["sha256"], "artifact hashes")
    digest.update(report)
    digest.update(history)
    rows = [json.loads(line) for line in history.splitlines()]
    interval = 500 if steps == 10000 else 1000
    check([r["step"] for r in rows] == list(range(interval, steps + 1, interval)), "training steps")
    best = min(rows, key=lambda r: r["val_mse"])
    c = json.loads(report)
    check(c["status"] == "complete" and c["protocol"] == "split_variance"
          and c["step"] == c["budget"] == steps and c["seed"] == seed
          and c.get("forecast_mode", "direct") == "direct" and rec["acceptance"]["status"] == "passed"
          and (c["best_step"], c["best_val_mse"]) == (best["step"], best["val_mse"]), "validation minimum")
    panel = c["scores"]["unseen_336"]
    check(panel["standardized_windows"] == 3600 and panel["standardized_customers"] == 40
          and panel["mse"] == c["test_mse"] and math.isfinite(panel["mse"]), "test panel")
    return panel["mse"], digest.digest()


def load_scores(roots):
    """One hash per explicit group in seed order, matching the primary run list."""
    def group(row):
        key = (row["model"], int(row["layers_budget"]), int(row["heads"]), row["objective"],
               float(row["peak_lr"]), int(row["constant"]), int(row["customers"]), int(row["offset"]),
               int(row["patch"]), int(row["steps"]), int(row["repeat"]))
        values, pins = {}, hashlib.sha256()
        for seed, run, status in zip(map(int, row["seeds"].split()), row["run_ids"].split(), row["status"], strict=True):
            entry = (*key, seed)
            score, pin = read_score(roots, run, entry, status)
            values[entry] = score
            pins.update(pin)
        if pins.hexdigest() != row["sha256"]:
            raise ValueError(f"Scientific inputs differ for Electricity ablation {key}")
        return values

    with Path(__file__).with_name("electricity-ablations.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    ids = [run for row in rows for run in row["run_ids"].split()]
    with ThreadPoolExecutor(max_workers=6) as pool:
        scores = {k: v for data in pool.map(group, rows) for k, v in data.items()}
    if len(scores) != len(ids) or len(set(ids)) != len(ids):
        raise ValueError("Duplicate Electricity ablation runs or settings")
    return scores


def cell(values):
    """Missing runs never silently shrink the denominator."""
    n = values.count("N")
    missing = values.count("I")
    if n or missing:
        notes = [f"{n} failed"] if n else []
        if missing:
            notes.append(f"{missing} incomplete")
        return text(" + ".join(notes), muted=True)
    return number(fmean(values), 6)


def ablations(roots):
    return tables(load_scores(roots))


def tables(scores):
    used = set()

    def score(model, *, layers=4, heads=None, objective="all", rate=0.001, constant=False, customers=241,
              offset=0, patch=8, steps=10000, seeds=PRIMARY, variants=False):
        h = heads or layers // 2
        values = []
        for seed in seeds:
            # The head sweep repeated twelve original controls. Use them here only for head comparisons.
            repeat = variants and model in ("query4", "exp") and layers in (4, 8) and h == layers // 2 and seed in PRIMARY
            key = (model, layers, h, objective, rate, int(constant), customers, offset, patch, steps, int(repeat), seed)
            if model == "b1_l1" and key not in scores:
                # A partial replication never enters an average.
                return text("Pending", muted=True)
            values.append(scores[key])
            used.add(key)
        return cell(values)

    def row(model, values):
        cells = list(values)
        if any("value" in x for x in cells) and all(x["text"] != "Pending" for x in cells):
            bold_lowest(cells)
        return [text(LABELS[model]), *cells]

    def panel(key, title, selector, options):
        return dict(key=key, title=title, selector=selector, tables=options)

    def table(choice, columns, rows, caption):
        return dict(choice=choice, head=["Model", *columns], rows=rows, caption=caption)

    objectives = (("all", "Every"), ("last", "Last"))
    customers, offsets, patches = [], [], []
    for objective, label in objectives:
        for rate in RATES_TESTED:
            choice = f"{label} · {rate}"
            settings = dict(objective=objective, rate=rate)
            customers.append(table(choice, ["8", "32", "128", "241"],
                [row(m, (score(m, customers=n, **settings) for n in (8, 32, 128, 241))) for m in MODELS],
                "Training customers from offset 0. Each mean uses three seeds at 0.87M without the constant. "
                "Bold marks the lowest error in each row."))
            by_offset = []
            for n in (8, 32):
                for model in OFFSET_MODELS:
                    cells = [score(model, customers=n, offset=i, **settings) for i in OFFSETS]
                    by_offset.append([text(f"{LABELS[model]} · {n}"), *cells])
            offsets.append(table(choice, [str(i) for i in OFFSETS], by_offset,
                "Rows give the model and number of training customers. Columns give the starting offset. "
                "Each mean requires all three seeds. Failed counts numerical stops."))
            trial = []
            for m in (*MODELS, "static2", "query2"):
                if m in ("static2", "query2"):
                    trial.append([text(LABELS[m]), text("—", muted=True), score(m, **settings), text("—", muted=True)])
                else:
                    trial.append(row(m, (score(m, patch=p, **settings) for p in (4, 8, 24))))
            patches.append(table(choice, ["4 h", "8 h", "24 h"], trial,
                "Each patch covers 4, 8 or 24 hours of a 336-hour history. Three seeds at 0.87M without the constant. "
                "A dash means the setting was not run. Bold marks the lowest error in each row."))

    supervision = [table(str(rate), ["Every patch", "Last patch", "One random patch"],
        [row(m, (score(m, objective=o, rate=rate, seeds=REPLICATION) for o in ("all", "last", "random"))) for m in MODELS],
        "Six replication seeds at 0.87M without the constant. A numerical failure prevents a complete mean. "
        "Bold marks the lowest available error in each row.") for rate in RATES_TESTED]

    rates = []
    for constant, sizes in ((True, (4, 8, 12)), (False, (4, 8))):
        for layers in sizes:
            choice = f"{SIZES[layers]} · {'on' if constant else 'off'}"
            rates.append(table(choice, [f"{label} · {rate}" for _, label in objectives for rate in RATES_TESTED],
                [row(m, (score(m, layers=layers, constant=constant, objective=obj, rate=rate)
                         for obj, _ in objectives for rate in RATES_TESTED)) for m in MODELS],
                "On and off refer to the constant coordinate. Every and Last specify the supervised patches. "
                "Each mean requires three seeds. Failed counts numerical stops. Bold marks the lowest available error in each row."))

    def large(m, **kwargs):
        return score(m, layers=12, rate=0.0001, constant=True, **kwargs)

    budgets = []
    for m in MODELS:
        short, long = [large(m, steps=n) for n in (10000, 40000)]
        if "value" in long and "value" in short:
            delta = long["value"] / short["value"] - 1
            change = text(f"{delta:+.2%}".replace("-", "−"))
        else:
            change = text("—", muted=True)
        budgets.append([*row(m, [short, long]), change])
    budget = [
        table("Training length", ["10k", "40k", "Change"], budgets,
              "Three matched seeds at 23M with every patch supervised and peak rate 0.0001. "
              "Negative changes mean lower error with the longer schedule. Bold marks the lower error."),
        table("10k replication", ["First 3 seeds", "Next 7 seeds", "All 10 seeds"],
              [[text(LABELS[m]), *[large(m, seeds=s) for s in (PRIMARY, EXTENDED[3:], EXTENDED)]] for m in MODELS],
              "At 23M and 10,000 updates, seven additional seeds supplement the three shared with the longer schedule.")]

    variants = []
    for layers, label in SIZES.items():
        models = ("linear", "affine", "query1", "query2", "static8", "query4", "query8", "sos4", "sos8",
                  *TPA, "exp", "softmax", "gdn")
        variants.append(table(label, ["1 head", "2 heads", "4 heads"],
            [row(m, (score(m, layers=layers, heads=h, constant=True, rate=RATES[layers], seeds=SEEDS, variants=True)
                     for h in (1, 2, 4))) for m in models],
            "Five seeds per setting with the constant coordinate. Bold marks the lowest mean in each row. "
            "Exp and Query degree 4 use the repeated head-sweep controls at 0.87M with two heads and 6.9M with four heads."))

    if unused := scores.keys() - used:
        raise ValueError(f"Unused Electricity ablation settings including {next(iter(unused))}")
    return [
        panel("ab-customers", "How many training customers?", "Supervision and peak rate", customers),
        panel("ab-offsets", "Which training customers?", "Supervision and peak rate", offsets),
        panel("ab-patches", "Patch length", "Supervision and peak rate", patches),
        panel("ab-objective", "Which patches receive a training loss?", "Peak rate", supervision),
        panel("ab-rates", "Peak learning rate and supervision", "Size and constant coordinate", rates),
        panel("ab-budget", "Training for 10,000 or 40,000 updates", "Comparison", budget),
        panel("ab-variants", "Linear and polynomial variants", "Model size", variants),
    ]
