"""Summarize the selected single-head fits at the three supplied scores."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import yaml

from scaffolds.records.selections import verify_pinned_runs


DIRECTORY = Path(__file__).resolve().parent
TARGETS = {"redundant": (1, 9, 9), "independent": (1, 3, 9)}
MODELS = {"exp": ("Exponential", "#216b8a"), "poly4": ("Polynomial", "#ac4a23")}


def exponential_optimum(rule):
    """The optimal geometric ratio matches the population mean of the supplied scores."""
    ratio = (4 + math.sqrt(313)) / 11 if rule == "redundant" else 3.0
    weights = np.array([1.0, ratio, ratio**2])
    p = np.asarray(TARGETS[rule]) / sum(TARGETS[rule])
    return weights, float(p @ np.log(p / (weights / weights.sum())))


def tolerance_milestones(rows, target, tolerance, min_remaining):
    """First in-tolerance evaluation and the start of a sufficiently long final streak."""
    first_hit = streak_start = None
    streak_length = 0
    for point in rows:
        weights = point["relative_weights"]
        if all(abs(weights[j] - target[j]) <= tolerance * target[j] for j in (1, 2)):
            if first_hit is None:
                first_hit = point["examples"]
            if streak_length == 0:
                streak_start = point["examples"]
            streak_length += 1
        else:
            streak_length = 0
    return first_hit, streak_start if streak_length >= min_remaining else None


def load_runs(directory):
    root = directory.parents[2]
    selection = yaml.safe_load((directory / "selection.yaml").read_text())
    study = Path(selection["study"]).name
    entries = [dict(entry, study=study) for entry in selection["runs"]]
    verify_pinned_runs(root, entries)
    expected = {(rule, model, seed) for rule in TARGETS for model in MODELS for seed in range(3)}
    coordinates = [(entry["rule"], entry["model"], entry["seed"]) for entry in entries]
    if len(entries) != len(expected) or set(coordinates) != expected:
        raise ValueError("Expected both models and all three seeds for each rule")

    outcomes, curves = [], {}
    analysis = selection["analysis"]
    for entry in entries:
        rule, model, seed = entry["rule"], entry["model"], entry["seed"]
        run = root / selection["study"] / "runs" / entry["run_id"]
        recipe = yaml.safe_load((run / "config.yaml").read_text())
        config = recipe["fixed_scores"]
        if (rule, model, seed) != (config["rule"], config["model"], config["seed"]):
            raise ValueError(f"Selection and configuration disagree for {run.name}")
        record = json.loads((run / "record.json").read_text())
        row = dict(rule=rule, model=model, seed=seed, run_id=run.name, status=record["status"],
                   terminal_examples=None, terminal_weight_1=None, terminal_weight_2=None,
                   terminal_kl_nats=None, first_in_tolerance_examples=None, sustained_examples=None)
        outcomes.append(row)
        if record["status"] != "complete":
            continue
        measurements = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        steps = [point["step"] for point in measurements]
        last_step = recipe["optim"]["total_steps"]
        if steps != [*range(0, last_step, recipe["train"]["eval_every"]), last_step]:
            raise ValueError(f"Missing evaluations in completed run {run.name}")
        for point in measurements:
            weights = point["relative_weights"]
            if (point["examples"] != point["step"] * recipe["data"]["batch_size"]
                    or len(weights) != 3 or weights[0] != 1 or not np.all(np.isfinite(weights))
                    or min(weights) < 0 or not math.isfinite(point["population_kl"])):
                raise ValueError(f"Invalid evaluation in {run.name} at step {point['step']}")
        curves[rule, model, seed] = measurements
        terminal = measurements[-1]
        first, sustained = tolerance_milestones(measurements, TARGETS[rule], analysis["relative_weight_tolerance"],
                                               analysis["min_remaining_evaluations"])
        row.update(terminal_examples=terminal["examples"], terminal_weight_1=terminal["relative_weights"][1],
                   terminal_weight_2=terminal["relative_weights"][2], terminal_kl_nats=terminal["population_kl"],
                   first_in_tolerance_examples=first, sustained_examples=sustained)
    return outcomes, curves


def group_outcomes(outcomes):
    groups = []
    for rule in TARGETS:
        for model in MODELS:
            selected = [row for row in outcomes if (row["rule"], row["model"]) == (rule, model)]
            completed = [row for row in selected if row["status"] == "complete"]
            group = dict(rule=rule, model=model, selected=len(selected), completed=len(completed))
            for key in ("first_in_tolerance", "sustained"):
                samples = [row[f"{key}_examples"] for row in completed if row[f"{key}_examples"] is not None]
                group[key] = len(samples)
                for label, func in (("mean", mean), ("median", median), ("min", min), ("max", max)):
                    group[f"{key}_examples_{label}"] = func(samples) if samples else None
            for key in ("terminal_weight_1", "terminal_weight_2", "terminal_kl_nats"):
                values = [row[key] for row in completed]
                for label, func in (("mean", mean), ("min", min), ("max", max)):
                    group[f"{key}_{label}"] = func(values) if values else None
            optimum, kl = exponential_optimum(rule)
            group.update(exp_optimal_weight_1=optimum[1], exp_optimal_weight_2=optimum[2], exp_minimum_kl_nats=kl)
            groups.append(group)
    return groups


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(curves, path):
    fig, axes = plt.subplots(2, 2, figsize=(8.1, 5.3), sharex=True, sharey=True, layout="constrained")
    titles = {"redundant": "One match is enough", "independent": "Each match triples the weight"}
    for col, rule in enumerate(TARGETS):
        optimum, _ = exponential_optimum(rule)
        for row, score in enumerate((1, 2)):
            ax = axes[row, col]
            ax.axhline(TARGETS[rule][score], color="#151515", ls="--", lw=1.3)
            if rule == "redundant":
                ax.axhline(optimum[score], color="#666666", ls=":", lw=1.4)
            for model, (_, color) in MODELS.items():
                traces = [trace for key, trace in curves.items() if key[:2] == (rule, model)]
                if traces:
                    xs = [p["examples"] for p in traces[0]]
                    if any([p["examples"] for p in trace] != xs for trace in traces):
                        raise ValueError(f"Evaluation intervals differ among {rule}/{model} seeds")
                    ys = np.array([[p["relative_weights"][score] for p in trace] for trace in traces])
                    ax.fill_between(xs, ys.min(axis=0), ys.max(axis=0), color=color, alpha=.18, lw=0)
                    ax.plot(xs, ys.mean(axis=0), color=color, lw=1.55)
            ax.set_xscale("symlog", linthresh=640)
            ax.set_xticks([0, 1000, 10000, 100000], ["0", "1k", "10k", "100k"])
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", lw=.6, alpha=.25)
            if row == 0:
                ax.set_title(titles[rule], fontsize=12)
            if col == 0:
                ax.set_ylabel(f"Score {score} / score 0\nweight ratio")
    fig.supxlabel("Sampled next colors seen in training", fontsize=10)
    handles = [Line2D([0], [0], color=color, lw=2.1, label=label) for label, color in MODELS.values()]
    handles += [Line2D([0], [0], color="#151515", ls="--", label="Target"),
                Line2D([0], [0], color="#666666", ls=":", label="Best possible exponential")]
    fig.legend(handles=handles, loc="outside upper center", ncols=4, frameon=False, fontsize=9)
    fig.savefig(path, dpi=165, metadata={"Software": "Matplotlib"})
    plt.close(fig)


def summarize(directory=DIRECTORY):
    outcomes, curves = load_runs(directory)
    write_csv(directory / "summary.csv", outcomes)
    write_csv(directory / "by_model.csv", group_outcomes(outcomes))
    plot(curves, directory / "learned_weights.png")


if __name__ == "__main__":
    summarize()
