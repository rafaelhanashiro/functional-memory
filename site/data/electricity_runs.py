"""Read the pinned Electricity comparisons. No search by score, date or scheduler state."""
import csv
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

SEEDS = (11, 23, 37, 53, 71)
SIZES = {4: "0.87M", 8: "6.9M", 12: "23M"}
HEADS = (1, 2, 4)
RATES = {4: 0.001, 8: 0.0001, 12: 0.0001}
HISTORIES = (96, 192, 336)


@dataclass(frozen=True)
class Score:
    mse: float
    days: tuple
    contexts: dict
    gradient: float


def read_run(roots, rid, key, seed):
    model, layers, heads, variant, objective, rate, constant = key
    path = next((root / rid for root in roots if (root / rid / "record.json").is_file()), None)
    if not path:
        raise FileNotFoundError(f"Missing Electricity run {rid}. Supply its runs directory with --runs.")
    record = json.loads((path / "record.json").read_bytes())

    def check(ok, field):
        if not ok:
            raise ValueError(f"{rid} failed verification of {field}")

    def read(filename, field):
        data = (path / filename).read_bytes()
        check(hashlib.sha256(data).hexdigest() == record[field]["sha256"], filename)
        return data

    check(record["run_id"] == rid and record["seed"] == seed, "identity")
    config = read("config.yaml", "config")
    digest = hashlib.sha256(config)
    if model != "ridge":
        lines = set(line.strip() for line in config.decode().splitlines())
        check({"protocol: split_variance", "context: 336", "horizon: 96", "patch: 8",
               "customers: 241", "total_steps: 10000", "batch_size: 64", f"seed: {seed}",
               f"num_heads: {heads}", f"objective: {objective}", f"learning_rate: {rate}"} <= lines
              and ("constant_feature: true" in lines) == constant, "recipe")
    if record["status"] == "numerical_failure":
        failure = record["numerical_failure"]
        evidence = (path / f"numerical_failure_step_{failure['step']}.json").read_bytes()
        check(json.loads(evidence) == failure and not constant, "numerical outcome")
        digest.update(evidence)
        if (path / "metrics.jsonl").exists():
            digest.update((path / "metrics.jsonl").read_bytes())
        return None, digest.digest()

    check(record["status"] == "complete" and not record.get("numerical_failure"), "status")
    data = read("completion.json", "completion")
    digest.update(data)
    c = json.loads(data)
    check(c["protocol"] == "split_variance", "protocol")
    if model == "ridge":
        scores = c["baselines"]["ridge"]
        return {h: scores[f"unseen_{h}"]["mse"] for h in HISTORIES}, digest.digest()

    metrics = read("metrics.jsonl", "metrics")
    digest.update(metrics)
    rows = [json.loads(row) for row in metrics.splitlines()]
    check([r["step"] for r in rows] == list(range(500, 10001, 500)), "measurement steps")
    best = min(rows, key=lambda r: r["val_mse"])
    check((best["step"], best["val_mse"]) == (c["best_step"], c["best_val_mse"]), "validation selection")
    family = "poly" if model.startswith(("query", "sos")) else model
    day = c.get("horizon_variant") or f"{family}_base"
    check(record["acceptance"]["status"] == "passed" and c["step"] == 10000 and c["seed"] == seed
          and c.get("comparison_layers", c["layers"]) == layers and c.get("heads", heads) == heads
          and c.get("forecast_mode", "direct") == "direct" and day == f"{family}_{variant}"
          and c["objective"] == objective and c["peak_rate"] == rate, "matched forecast")
    if model == "b1":
        check(record["runtime"]["attention_implementation"] == "triton_b1", "fused TPA (8, 1)")
    panel = c["scores"]["unseen_336"]
    check(panel["standardized_customers"] == 40 and panel["standardized_windows"] == 3600
          and panel["mse"] == c["test_mse"] and math.isfinite(panel["mse"]), "unseen test panel")
    leads = panel["mse_by_lead"]
    check(len(leads) == 96 and math.isclose(fmean(leads), panel["mse"], abs_tol=1e-8), "forecast leads")
    days = tuple(fmean(leads[i:i + 24]) for i in range(0, 96, 24))
    contexts = {h: c["scores"][f"unseen_{h}"]["mse"] for h in HISTORIES}
    return Score(panel["mse"], days, contexts, rows[0]["grad_norm_max"]), digest.digest()


def load(roots):
    """Each CSV row pins a setting, its seed order and the combined scientific inputs."""
    with Path(__file__).with_name("electricity-runs.csv").open(encoding="utf-8") as stream:
        settings = list(csv.DictReader(stream))
    ids = [row[str(s)] for row in settings for s in SEEDS if row[str(s)]]
    if len(ids) != len(set(ids)):
        raise ValueError("Electricity run reused across settings")

    def group(row):
        key = (row["model"], int(row["layers_budget"]), int(row["heads"]), row["variant"],
               row["objective"], float(row["peak_lr"]), bool(int(row["constant"])))
        items = [read_run(roots, row[str(s)], key, s) for s in SEEDS if row[str(s)]]
        digest = hashlib.sha256(b"".join(pin for _, pin in items))
        if digest.hexdigest() != row["sha256"]:
            raise ValueError(f"Scientific inputs differ for {key}")
        return key, [result for result, _ in items]

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = dict(pool.map(group, settings))
    if len(results) != len(settings):
        raise ValueError("Duplicate Electricity setting")
    return results
