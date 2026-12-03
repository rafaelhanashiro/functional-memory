"""Measure the learned outputs and attention weights for each one-head color game."""

import argparse
import csv
import hashlib
from itertools import permutations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import yaml

from scaffolds.records.selections import verify_pinned_runs


DIRECTORY = Path(__file__).resolve().parent
WEIGHTS = {"redundant": (1, 9, 9), "independent": (1, 3, 9)}
MODELS = {"exp": ("Exponential", "#216b8a"), "poly4": ("Polynomial", "#ac4a23")}
POSITIONS = ("first", "second", "third", "draw")


def read_json(path):
    return json.loads(path.read_bytes())


def write_csv(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize_head(snapshot, metric, rule, identity):
    """Cross-check scores and probabilities for the six orders, then summarize by position."""
    cases = snapshot["permutations"]
    if len(cases) != 6 or {tuple(c["colors"]) for c in cases} != set(permutations(range(3))):
        raise ValueError(f"Expected all six color orderings for {identity['run_id']}")
    if snapshot["step"] != metric["step"]:
        raise ValueError(f"Diagnostic and metric steps disagree for {identity['run_id']}")
    probs, scores, weights = (np.array([c[key] for c in cases], dtype=float)
                              for key in ("answer_probs", "scores", "weights"))
    if any(array.shape != (6, 4) or not np.isfinite(array).all() for array in (probs, scores, weights)):
        raise ValueError("Each ordering must have four finite outputs, scores and weights")
    if np.any(probs[:, :3] <= 0) or np.any(probs[:, 3] < 0) or not np.allclose(probs.sum(axis=1), 1., atol=2e-6):
        raise ValueError("Invalid next-token probability distribution")
    if np.any(weights < 0) or np.any(weights.sum(axis=1) == 0):
        raise ValueError("Invalid attention weight distribution")
    share = weights / weights.sum(axis=1, keepdims=True)
    target = np.array([*WEIGHTS[rule], 0.]) / sum(WEIGHTS[rule])
    divergence = (target[:3] * np.log(target[:3] / probs[:, :3])).sum(axis=1)
    max_error = abs(probs - target).max()
    if (not np.allclose(probs.mean(axis=0), metric["mean_answer_probs"], atol=2e-6)
            or not np.isclose(divergence.mean(), metric["answer_kl"], rtol=1e-5, atol=2e-6)
            or not np.isclose(max_error, metric["max_probability_error"], rtol=1e-5, atol=2e-6)):
        raise ValueError(f"Six-order probe disagrees with evaluation for {identity['run_id']}")
    return [dict(identity, position=name, target=target[i], mean_prediction=probs[:, i].mean(),
                 min_prediction=probs[:, i].min(), max_prediction=probs[:, i].max(),
                 mean_qk_score=scores[:, i].mean(), mean_kernel_weight=weights[:, i].mean(),
                 mean_kernel_share=share[:, i].mean())
            for i, name in enumerate(POSITIONS)]


def read_selection(directory, filename, expected, pin_probes):
    selection_path = directory / filename
    selection = yaml.safe_load(selection_path.read_bytes())
    root = directory.parents[2]
    study = Path(selection["study"])
    if study != Path("experiments/bottom_up"):
        raise ValueError("Expected the bottom-up study")
    entries = selection["runs"]
    verify_pinned_runs(root, [dict(entry, study=study.name) for entry in entries])
    coords = [(e["rule"], e["model"], e["seed"]) for e in entries]
    if len(coords) != len(expected) or set(coords) != expected or len({e["run_id"] for e in entries}) != len(coords):
        raise ValueError("Expected one selected run per rule, model and seed")
    outcomes, heads, traces = [], [], {}
    for e in entries:
        rid, rule, model, seed = (e[k] for k in ("run_id", "rule", "model", "seed"))
        run = root / study / "runs" / rid
        record = read_json(run / "record.json")
        config = yaml.safe_load((run / "config.yaml").read_bytes())
        actual_degree = config["model"]["attention_degree"]
        if config["train"]["seed"] != seed or actual_degree != (4 if model == "poly4" else None):
            raise ValueError(f"Selected mechanism or seed differs from {rid}'s recipe")
        identity = dict(rule=rule, model=model, seed=seed, run_id=rid)
        row = dict(identity, status=record["status"], stop_reason=None)
        outcomes.append(row)
        if record["status"] != "complete":
            continue
        metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        by_step = {m["step"]: m for m in metrics}
        if not metrics or len(by_step) != len(metrics) or list(by_step) != sorted(by_step):
            raise ValueError(f"Missing or unordered evaluations for {rid}")
        last = metrics[-1]
        completion = read_json(run / "completion.json")
        validation_best = read_json(run / "best_validation.json")
        best = by_step[validation_best["step"]]
        if (last["step"] != completion["step"] or record["selected_checkpoint"]["step"] != best["step"]):
            raise ValueError(f"Checkpoint identity mismatch for {rid}")
        expected_best = min(metrics, key=lambda r: (r["answer_kl"], -r["step"]))
        if expected_best["step"] != best["step"]:
            raise ValueError(f"Selected step does not minimize exact answer KL in {rid}")
        row["stop_reason"] = completion["stop_reason"]
        row["terminal_examples"] = last["examples"]
        raw = (run / "head_probe.json").read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if pin_probes:
            e["probe_sha256"] = digest
        elif e.get("probe_sha256") != digest:
            raise ValueError(f"Missing or stale head probe pin for {rid}")
        probe = json.loads(raw)
        for label, metric in (("terminal", last), ("best", best)):
            for key in ("step", "answer_kl", "max_probability_error", "validation_nll"):
                row[f"{label}_{key}"] = metric[key]
            for name, probability in zip(POSITIONS, metric["mean_answer_probs"], strict=True):
                row[f"{label}_{name}_prob"] = probability
            heads.extend(summarize_head(probe[label], metric, rule, dict(identity, checkpoint=label, step=metric["step"])))
        traces[rule, model, seed] = metrics
    if pin_probes:
        selection_path.write_text(yaml.safe_dump(selection, sort_keys=False, allow_unicode=True))
    return selection, outcomes, heads, traces


def compare_prefix(original, repeat):
    """Compare every logged measurement, guarding schedule and categorical fields exactly."""
    if len(repeat) <= len(original):
        raise ValueError("Completed repeat has no measurements beyond the original run")
    identical = True
    within_tolerance = True
    max_difference = 0.
    for before, after in zip(original, repeat[:len(original)], strict=True):
        if before.keys() != after.keys():
            raise ValueError("Metric fields disagree between original and repeated prefix")
        for name, value in before.items():
            observed = after[name]
            if name in {"step", "examples", "learning_rate"} or value is None or observed is None:
                if value != observed:
                    raise ValueError(f"Repeated prefix changed {name} at step {before['step']}")
                continue
            a, b = np.asarray(value), np.asarray(observed)
            if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f"Invalid {name} at repeated step {before['step']}")
            max_difference = max(max_difference, np.max(np.abs(a - b)))
            identical &= np.array_equal(a, b)
            within_tolerance &= np.allclose(a, b, rtol=2**-7, atol=1e-5)
    return dict(prefix_evaluations=len(original), prefix_last_step=original[-1]["step"],
                prefix_exact=bool(identical), prefix_close=bool(within_tolerance),
                prefix_max_abs_difference=max_difference)


def summarize(directory=DIRECTORY, pin_probes=False):
    expected = {(rule, model, seed) for rule in WEIGHTS for model in MODELS for seed in range(3)}
    selection, outcomes, heads, traces = read_selection(directory, "selection.yaml", expected, pin_probes)
    ids = ("rule", "model", "seed", "run_id")
    metric_fields = [f"{which}_{key}" for which in ("terminal", "best")
                     for key in ("step", "answer_kl", "max_probability_error", "validation_nll",
                                 *(f"{p}_prob" for p in POSITIONS))]
    summary_fields = [*ids, "status", "stop_reason", "terminal_examples", *metric_fields]
    head_fields = [*ids, "checkpoint", "step", "position", "target", "mean_prediction", "min_prediction",
                   "max_prediction", "mean_qk_score", "mean_kernel_weight", "mean_kernel_share"]
    write_csv(directory / "summary.csv", outcomes, summary_fields)
    write_csv(directory / "head_weights.csv", heads, head_fields)
    grouped = []
    for rule in WEIGHTS:
        for model in MODELS:
            selected = [r for r in outcomes if (r["rule"], r["model"]) == (rule, model)]
            complete = [r for r in selected if r["status"] == "complete"]
            group = dict(rule=rule, model=model, completed=len(complete), selected=len(selected))
            for measure in ("terminal_step", "terminal_answer_kl", "best_answer_kl", "terminal_max_probability_error",
                            "best_max_probability_error", *(f"terminal_{p}_prob" for p in POSITIONS)):
                values = [r[measure] for r in complete]
                for statistic, function in (("mean", np.mean), ("min", min), ("max", max)):
                    group[f"{measure}_{statistic}"] = function(values) if values else None
            grouped.append(group)
    write_csv(directory / "by_model.csv", grouped, grouped[0].keys())
    extension_lines = {}
    if (directory / "extension_selection.yaml").exists():
        expected = {("independent", model, 1) for model in MODELS}
        _, extra, extra_heads, repeats = read_selection(directory, "extension_selection.yaml", expected, pin_probes)
        parents = {(r["rule"], r["model"], r["seed"]): r for r in outcomes}
        for row in extra:
            key = row["rule"], row["model"], row["seed"]
            row["original_run_id"] = parents[key]["run_id"]
            if row["run_id"] == row["original_run_id"]:
                raise ValueError("A matched repeat must have its own run ID")
            if row["status"] != "complete":
                continue
            row.update(compare_prefix(traces[key], repeats[key]))
            extension_lines[key] = (repeats[key][len(traces[key]) - 1:] if row["prefix_close"] else repeats[key])
        verification = ("original_run_id", "prefix_evaluations", "prefix_last_step", "prefix_exact", "prefix_close",
                        "prefix_max_abs_difference")
        write_csv(directory / "extensions.csv", extra, [*summary_fields, *verification])
        write_csv(directory / "extension_head_weights.csv", extra_heads, head_fields)
    plot(traces, extension_lines, directory / "answer_error.png", selection["convergence"]["max_probability_error"])


def plot(traces, extension_lines, path, tolerance):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), sharex=True, sharey=True, layout="constrained")
    for axis, (rule, weights) in zip(axes, WEIGHTS.items(), strict=True):
        axis.axhline(100 * tolerance, color="#454545", lw=1.15, ls="--")
        for model, (label, color) in MODELS.items():
            for seed in range(3):
                values = traces.get((rule, model, seed))
                if values:
                    axis.plot([p["examples"] for p in values], [100 * p["max_probability_error"] for p in values],
                              color=color, alpha=.78, lw=1.05, label=label if seed == 0 else None)
            extension = extension_lines.get((rule, model, 1))
            if extension:
                axis.plot([p["examples"] for p in extension], [100 * p["max_probability_error"] for p in extension],
                          color=color, ls=":", lw=1.6, marker="o", markevery=[-1], markersize=3)
        axis.set_title("Target weights " + " : ".join(map(str, weights)), fontsize=11)
        axis.set_yscale("symlog", linthresh=.1)
        axis.set_yticks([0, .1, 1, 10, 100], labels=["0", "0.1", "1", "10", "100"])
        axis.grid(axis="y", color="#d7dde0", lw=.6)
        axis.spines[["top", "right"]].set_visible(False)
        axis.xaxis.set_major_formatter(FuncFormatter(
            lambda x, _: f"{x / 1e6:g}M" if x >= 1e6 else f"{x / 1e3:g}k" if x >= 1e3 else f"{x:g}"))
    axes[0].set_ylabel("Worst probability error\n(percentage points)")
    fig.supxlabel("Sampled next colors seen in training", fontsize=10)
    handles = [plt.Line2D([], [], color=color, lw=2, label=label) for label, color in MODELS.values()]
    handles.append(plt.Line2D([], [], color="#454545", ls="--", label="Error tolerance"))
    if extension_lines:
        handles.append(plt.Line2D([], [], color="#454545", ls=":", label="Extended seed 1"))
    fig.legend(handles=handles, loc="outside upper center", ncols=len(handles), frameon=False)
    fig.savefig(path, dpi=180, metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin-probes", action="store_true")
    summarize(pin_probes=parser.parse_args().pin_probes)
