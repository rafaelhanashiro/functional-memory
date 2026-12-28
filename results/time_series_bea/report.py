"""Reproduce the terminal GIFT-Eval comparison and its public tables."""

import json
import math
import statistics
from pathlib import Path

import yaml

from scaffolds.records import load_run
from scaffolds.records.selections import verify_pinned_runs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SITE = ROOT / "site/data/time-series-bea.json"
README = HERE / "README.md"
STUDY = "time_series_bea"
MODELS = {"softmax", "exp_hrms", "mos", "tpa_l1", "tpa_l2", "tpa_geom"}
FIELDS = ("domain", "horizon", "seasonality", "series", "windows")


def _aggregate(rows, recorded, metrics):
    """Verify each published mean against the individual configurations."""
    values = {m: statistics.geometric_mean(r[m] for r in rows) for m in metrics}
    values["wql_arithmetic"] = statistics.fmean(r["wql"] for r in rows)
    if recorded["count"] != len(rows) or any(
        not math.isclose(value, recorded[key], rel_tol=1e-12) for key, value in values.items()
    ):
        raise ValueError("Inconsistent GIFT-Eval aggregate")
    return {key: recorded[key] for key in ("count", *values)}


def _scores(scores, metrics):
    rows = scores["configs"]
    domains = sorted({r["domain"] for r in rows.values()})
    if len(rows) != 97 or len(domains) != 7 or set(domains) != set(scores["domains"]):
        raise ValueError("Incomplete GIFT-Eval panel")
    return {
        "aggregate": _aggregate(rows.values(), scores["aggregate"], metrics),
        "domains": {
            domain: _aggregate([r for r in rows.values() if r["domain"] == domain],
                               scores["domains"][domain], metrics)
            for domain in domains
        },
        "configs": {name: {k: row[k] for k in (*FIELDS, *metrics)} for name, row in rows.items()},
    }


def collect(selection):
    settings = selection["settings"]
    entries = selection["runs"]
    if len(entries) != len(MODELS) or {e["role"] for e in entries} != MODELS:
        raise ValueError("Expected one run per attention mechanism")
    verify_pinned_runs(ROOT, entries)
    runs = []
    reference = None
    for entry in entries:
        path = ROOT / "experiments" / STUDY / "runs" / entry["run_id"]
        record = load_run(path)
        config = yaml.safe_load((path / "config.yaml").read_text())
        metadata = json.loads((path / "metadata.json").read_text())
        result = json.loads((path / "completion.json").read_text())
        if not (
            entry["study"] == STUDY
            and record["status"] == result["status"] == "complete"
            and config["model"]["attention_kernel"] == entry["role"] == metadata["mechanism"]
            and metadata["parameter_count"] == record["parameter_count"]
            and config["model"]["initialization"] == "transformer_reference"
            and config["train"]["evaluation"] == settings["evaluation"]
            and config["train"]["seed"] == settings["seed"] == metadata["seed"]
            and config["train"]["selection"] == result["selection"] == settings["selection"] == "terminal"
            and config["optim"]["total_steps"] == result["step"] == settings["steps"]
        ):
            raise ValueError(f"Unexpected recipe or outcome for {entry['run_id']}")
        scores = result["scores"]
        panel = {k: [r[f] for f in (*FIELDS, "labels", "mase_labels")] for k, r in scores["configs"].items()}
        shape = tuple(config["model"][key] for key in ("num_layers", "hidden_size", "num_heads"))
        train = {k: v for k, v in config["train"].items() if k not in ("workdir", "checkpoint_dir")}
        shared = (shape, train, config["data"], config["optim"], panel)
        if reference is not None and shared != reference:
            raise ValueError(f"Unmatched recipe or evaluation panel for {entry['run_id']}")
        reference = shared
        runs.append({
            "model": entry["role"], "run_id": entry["run_id"], "parameter_count": metadata["parameter_count"],
            **_scores(scores, settings["metrics"]),
        })
    return {"study": STUDY, "seed": settings["seed"], "steps": settings["steps"], "runs": runs}


def table(selection, runs):
    settings = selection["settings"]
    control = next(r["aggregate"]["point_mase_ratio"] for r in runs if r["model"] == settings["control"])
    lines = [
        "| Attention | Run | Point MASE ratio | vs. softmax | Median MASE ratio | WQL |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for entry, run in zip(selection["runs"], runs, strict=True):
        scores = run["aggregate"]
        point = scores["point_mase_ratio"]
        delta = "—" if run["model"] == settings["control"] else f"{point / control - 1:+.2%}"
        lines.append(f"| {entry['label']} | {run['run_id']} | {point:.6f} | {delta} "
                     f"| {scores['median_mase_ratio']:.6f} | {scores['wql']:.6f} |")
    return "\n".join(lines)


def render():
    selection = yaml.safe_load((HERE / "selection.yaml").read_text())
    data = collect(selection)
    start, _, end = README.read_text().split("<!-- scores -->")
    readme = "<!-- scores -->".join((start, "\n" + table(selection, data["runs"]) + "\n", end))
    return {SITE: json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", README: readme}


if __name__ == "__main__":
    for target, text in render().items():
        target.write_text(text)
