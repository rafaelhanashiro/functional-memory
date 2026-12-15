"""Regenerate ETTh1 tables and primary comparison figures from pinned measurements."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
import numpy as np
import yaml

from scaffolds.records.selections import verify_pinned_runs


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SETTINGS = ("context", "horizon", "patch_len", "centering", "learning_rate")
BASELINES = ("last", "day", "linear")
NEURAL = ("softmax", "exp", "static", "query")
STYLE = {
    "last": ("Last value", "#8b7564", ":"),
    "day": ("Repeat 24 h", "#82919e", "--"),
    "linear": ("Linear", "#238353", "-."),
    "softmax": ("Softmax", "#52525b", "--"),
    "exp": ("Unnormalized exp", "#146d8a", "-"),
    "static": ("Static poly", "#b44b16", (0, (5, 1.5))),
    "query": ("Query poly", "#7c3aed", "-"),
}


def load_runs(selection: dict, root: Path):
    """Keep unfinished runs visible and never choose among duplicate coordinates."""
    study = Path(selection["study"]).name
    entries = [dict(entry, study=study) for entry in selection["runs"]]
    verify_pinned_runs(root, entries)
    groups = defaultdict(dict)
    rows = []
    for entry in entries:
        if entry["role"] == "temporal_holdout":
            continue  # Independent later targets are reported by temporal.py.
        run_id = entry["run_id"]
        run = root / "experiments" / study / "runs" / run_id
        status = json.loads((run / "record.json").read_text())["status"]
        baseline = entry["role"] == "baseline"
        settings = {k: entry[k] for k in (SETTINGS[:2] if baseline else SETTINGS)}
        seed = None if baseline else entry["seed"]
        expected = dict(settings)
        if not baseline:
            config = yaml.safe_load((run / "config.yaml").read_text())
            if config["model"]["initialization"] == "flax_default":
                raise ValueError(f"{run_id} uses Flax initialization")
            if (entry["role"] == "primary") != (settings == selection["primary"]):
                raise ValueError(f"Primary settings and role disagree for {run_id}")
            if entry["mechanism"] not in NEURAL:
                raise ValueError(f"Unknown mechanism in {run_id}")
            expected.update(seed=seed, mechanism=entry["mechanism"])
        finished = status == "complete"
        completion = {}
        best = {}
        if finished:
            completion = json.loads((run / "completion.json").read_text())
            if any(completion[key] != value for key, value in expected.items()):
                raise ValueError(f"Selection and measured settings disagree for {run_id}")
            if not baseline:
                best = json.loads((run / "best_validation.json").read_text())
                if best["step"] != completion["best_step"] or best["epoch"] != completion["best_epoch"]:
                    raise ValueError(f"Validation-best checkpoint mismatch in {run_id}")
        key = tuple(settings.values())
        for method in BASELINES if baseline else (entry["mechanism"],):
            samples = groups[key, method]
            if seed in samples:
                raise ValueError(f"Duplicate ETTh1 setting {key}, {method}, seed {seed}")
            result = completion["baselines"][method] if baseline and finished else completion
            if finished:
                leads = result["test_mse_by_lead"]
                if len(leads) != settings["horizon"] or not np.isclose(np.mean(leads), result["test_mse"]):
                    raise ValueError(f"Per-lead MSE disagrees with test MSE for {run_id}, {method}")
            samples[seed] = result
            rows.append({
                "run_id": run_id, "role": entry["role"], "status": status,
                **{k: settings.get(k) for k in SETTINGS}, "mechanism": method, "seed": seed,
                "parameter_count": completion.get("parameter_count"), "ridge_alpha": result.get("alpha"),
                "best_epoch": best.get("epoch"), "best_step": best.get("step"),
                "best_val_mse": best.get("val_mse"), "terminal_epoch": completion.get("epoch"),
                "terminal_val_mse": completion.get("val_mse"), "test_mse": result.get("test_mse"),
                "test_mae": result.get("test_mae"),
            })
            if entry["role"] == "primary" and finished:
                result["curve"] = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()
                                   if line.strip()]
    return rows, groups


def describe(values, name):
    return {
        f"{name}_mean": np.mean(values) if len(values) else None,
        f"{name}_sd": np.std(values, ddof=1) if len(values) > 1 else None,
    }


def aggregate(groups, primary):
    """Pair within each setting and seed, including the same daily origin groups."""
    grouped, pairs = [], []
    for (key, method), samples in groups.items():
        setting = {k: None for k in SETTINGS}
        setting.update(zip(SETTINGS, key))
        role = "baseline" if method in BASELINES else "primary" if key == primary else "followup"
        identity = dict(role=role, **setting, mechanism=method)
        complete = {seed: result for seed, result in samples.items() if result}
        row = dict(identity, selected=len(samples), complete=len(complete))
        for metric in ("test_mse", "test_mae"):
            row.update(describe([run[metric] for run in complete.values()], metric))
        for reference in ("linear", "last"):
            baseline = groups.get((key[:2], reference), {}).get(None)
            row[f"test_mse_ratio_to_{reference}"] = (
                row["test_mse_mean"] / baseline["test_mse"] if complete and baseline else None
            )
        grouped.append(row)
        if method not in ("static", "query"):
            continue
        for control in ("exp", "softmax"):
            matched = groups.get((key, control), {})
            seeds = sorted(seed for seed in complete if matched.get(seed))
            pair = dict(identity, control=control, n_pairs=len(seeds), seeds=" ".join(map(str, seeds)))
            for metric in ("test_mse", "test_mae"):
                delta = [complete[s][metric] - matched[s][metric] for s in seeds]
                pair.update(describe(delta, metric + "_delta"))
                pair[metric + "_wins"] = sum(d < 0 for d in delta)
            # Consecutive origins share targets. These counts describe variation over
            # time and are not an independent sample for significance testing.
            daily = [np.subtract(complete[s]["test_mse_by_day"], matched[s]["test_mse_by_day"])
                     for s in seeds]
            pair["origin_groups"] = len(daily[0]) if daily else None
            pair["origin_group_mse_wins"] = int((np.mean(daily, axis=0) < 0).sum()) if daily else None
            pairs.append(pair)
    return grouped, pairs


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sensitivity(groups, seeds):
    """Restrict every robustness check to the original matched seeds."""
    rows = []
    for key in sorted({key for key, _ in groups if len(key) == len(SETTINGS) and key[3] != "residual"}):
        row = dict(zip(SETTINGS, key))
        row.update(seeds=" ".join(map(str, seeds)))
        for method in NEURAL:
            results = [groups[key, method].get(seed) for seed in seeds]
            row[method + "_mse"] = (
                np.mean([r["test_mse"] for r in results]) if all(results) else None
            )
        for method in BASELINES:
            baseline = groups[key[:2], method].get(None)
            row[method + "_mse"] = baseline["test_mse"] if baseline else None
        rows.append(row)
    return rows


def replication(groups, selection):
    """Report newly added seeds separately for the two equal-length tasks."""
    check = selection["replication"]
    cohorts = {"initial": selection["sensitivity_seeds"], "additional": check["seeds"]}
    if sorted(cohorts["initial"] + cohorts["additional"]) != sorted(selection["seeds"]):
        raise ValueError("Expected two disjoint cohorts covering all seeds")
    rows = []
    for task in check["tasks"]:
        key = (*task, check["patch_len"], check["centering"], check["learning_rate"])
        ridge = groups[key[:2], "linear"][None]
        for cohort, seeds in cohorts.items():
            for method in NEURAL:
                samples = [groups[key, method][seed] for seed in seeds]
                row = dict(zip(SETTINGS, key))
                row.update(cohort=cohort, seeds=" ".join(map(str, seeds)), mechanism=method,
                           ridge_mse=ridge["test_mse"], ridge_mae=ridge["test_mae"])
                for metric in ("test_mse", "test_mae"):
                    row.update(describe([s[metric] for s in samples], metric))
                for control in ("linear", "softmax", "exp"):
                    controls = ([ridge] * len(seeds) if control == "linear"
                                else [groups[key, control][seed] for seed in seeds])
                    deltas = [s["test_mse"] - c["test_mse"] for s, c in zip(samples, controls, strict=True)]
                    row[control + "_mse_delta"] = np.mean(deltas) if method != control else None
                    row[control + "_wins"] = sum(d < 0 for d in deltas) if method != control else None
                rows.append(row)
    return rows


def save(fig, directory, stem):
    fig.savefig(directory / f"{stem}.png", dpi=180, metadata={"Software": "Matplotlib"})
    fig.savefig(directory / f"{stem}.pdf", metadata={
        "CreationDate": None, "ModDate": None, "Creator": "Matplotlib",
    })
    plt.close(fig)


def line_style(method):
    label, color, style = STYLE[method]
    return dict(label=label, color=color, ls=style, lw=1.6)


def scores(primary, directory):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2), sharey=True, layout="constrained")
    methods = (*NEURAL, *BASELINES)
    labels = []
    for index, method in enumerate(methods):
        label, color, _ = STYLE[method]
        samples = primary[method]
        completed = [r for r in samples.values() if r]
        if len(completed) != len(samples):
            label += f" ({len(completed)}/{len(samples)})"
        labels.append(label)
        for ax, metric in zip(axes, ("test_mse", "test_mae")):
            values = [run[metric] for run in completed]
            if not values:
                ax.text(.5, index, "Unavailable", transform=ax.get_yaxis_transform(),
                        ha="center", va="center", color="#98392f")
                continue
            if method in NEURAL and len(values) > 1:
                ax.scatter(values, index + np.linspace(-.15, .15, len(values)), s=19,
                           color=color, alpha=.47, linewidth=0, zorder=3)
            sd = np.std(values, ddof=1) if len(values) > 1 else None
            ax.errorbar(np.mean(values), index, xerr=sd, capsize=3, lw=1.4, fmt="D",
                        color=color, markeredgecolor="white", markeredgewidth=.7, markersize=7,
                        zorder=4)
            ax.text(1.025, index, f"{np.mean(values):.4f}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=9, color="#27272a")
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].set_ylim(len(methods) - .45, -.55)
    for ax, metric in zip(axes, ("Mean squared error", "Mean absolute error")):
        ax.set_title(metric)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.margins(x=.1)
        ax.set_xlim(left=0)
        ax.axhline(len(NEURAL) - .5, color="#cbd0d5", lw=.9)
        ax.grid(axis="x")
    fig.suptitle("ETTh1   ·   336 h context → 96 h forecast   ·   Test error in standardized units")
    fig.supxlabel("Diamonds show means, dots show individual seeds and whiskers show ±1 seed SD.",
                  fontsize=9)
    save(fig, directory, "scores")


def by_lead(panel, directory):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.25), layout="constrained")
    titles = ("Levels", "Predict change", "Center + predict change")
    for ax, runs, title in zip(axes, panel.values(), titles, strict=True):
        for method in (*BASELINES, *NEURAL):
            leads = [r["test_mse_by_lead"] for r in runs[method].values() if r]
            if leads:
                ax.plot(np.arange(1, 97), np.mean(leads, axis=0), **line_style(method))
        ax.set(xlabel="Hours ahead", title=title, xlim=(1, 96), xticks=(1, 24, 48, 72, 96))
        ax.grid()
    change_limit = max(ax.get_ylim()[1] for ax in axes[1:])
    for ax in axes[1:]:
        ax.set_ylim(0, change_limit)
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("Mean test MSE")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=7, frameon=False, fontsize=9)
    fig.suptitle("ETTh1   ·   Error by lead time with 336 h of history   ·   Levels use a wider MSE scale")
    save(fig, directory, "by_lead")


def forecasts(panel, directory, seed):
    """Use fixed, common windows and one prespecified seed, without ensembling."""
    samples = {"linear": panel["none"]["linear"][None]}
    samples.update({name: panel["none"][name][seed] for name in NEURAL})
    samples["change"] = panel["residual"]["query"][seed]
    samples["centered"] = panel["last"]["query"][seed]
    styles = {method: line_style(method) for method in ("linear", *NEURAL)}
    styles["query"].update(label="Query poly, levels")
    styles.update(change=dict(label="Query poly, change", color="#be185d", lw=1.6, ls="-"),
                  centered=dict(label="Query poly, centered", color="#007d8b", lw=1.6, ls="--"))
    reference = next(r["examples"] for r in samples.values() if r)
    fig, axes = plt.subplots(len(reference), 1, figsize=(10.2, 7.3), layout="constrained", sharex=True)
    for i, (ax, example) in enumerate(zip(axes, reference)):
        future = np.arange(1, 97)
        past = np.arange(1 - len(example["history"]), 1)
        ax.axvspan(past[0], 0, color="#eef1f3")
        ax.plot(np.r_[past, future], example["history"] + example["target"],
                label="Observed", lw=1.9, color="#14171b", zorder=4)
        for method, sample in samples.items():
            if not sample:
                continue
            other = sample["examples"][i]
            if (other["origin"] != example["origin"] or not np.allclose(other["target"], example["target"])
                    or not np.allclose(other["history"], example["history"])):
                raise ValueError("Forecast examples must share origins, observations and scaling")
            ax.plot(future, other["prediction"], **styles[method])
        ax.set_title(f"First forecast index {example['origin']:,}", loc="left", fontsize=9.5)
        ax.set(xticks=(-36, -24, -12, 0, 12, 24, 36, 48, 60, 72, 84, 96), xlim=(past[0], 96))
        ax.grid(axis="y")
    fig.suptitle(f"ETTh1   ·   Four-day forecasts   ·   Seed {seed}   ·   Attention controls predict levels")
    fig.supylabel("Oil temperature in training standard deviations", fontsize=10)
    axes[-1].set_xlabel("Hours from the last observed reading (shading shows the final 48 h of context)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    save(fig, directory, "forecasts")


def learning(primary, directory):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), layout="constrained")
    for method in NEURAL:
        samples = [r for r in primary[method].values() if r]
        if not samples:
            continue
        for ax, metric in zip(axes, ("train_mse", "val_mse")):
            at_epoch = defaultdict(list)
            for run in samples:
                values = {row["epoch"]: row[metric] for row in run["curve"] if row.get(metric) is not None}
                ax.plot(list(values), list(values.values()), color=STYLE[method][1], alpha=.28, lw=.75)
                if metric == "val_mse":
                    epoch = run["best_epoch"]
                    ax.scatter(epoch, values[epoch], color=STYLE[method][1], edgecolor="white",
                               linewidth=.6, s=28, zorder=4)
                for epoch, value in values.items():
                    at_epoch[epoch].append(value)
            epochs = sorted(epoch for epoch, values in at_epoch.items() if len(values) == len(samples))
            ax.plot(epochs, [np.mean(at_epoch[e]) for e in epochs], **line_style(method))
    axes[0].set_yscale("log")
    for ax, title in zip(axes, ("Training", "Validation")):
        ax.set(title=title, xlabel="Epoch", ylabel="MSE")
        ax.grid(axis="y", which="both")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color="#52525b", marker="o", ls="none", ms=5))
    labels.append("Validation minimum per seed")
    fig.legend(handles, labels, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=9)
    fig.suptitle("ETTh1   ·   Forecasting levels at 336 h → 96 h   ·   Seed means and individual runs")
    save(fig, directory, "learning")


def main():
    selection = yaml.safe_load((HERE / "selection.yaml").read_text())
    primary = tuple(selection["primary"][k] for k in SETTINGS)
    if primary[:2] != (336, 96):
        raise ValueError("The primary ETTh1 comparison uses 336 h of history and a 96 h horizon")
    rows, groups = load_runs(selection, ROOT)
    grouped, pairs = aggregate(groups, primary)
    panel = {}
    for mode in ("none", "residual", "last"):
        key = (*primary[:3], mode, primary[4])
        samples = {m: groups[key, m] for m in NEURAL}
        samples.update({m: groups[key[:2], m] for m in BASELINES})
        for method, runs in samples.items():
            if set(runs) != (set(selection["seeds"]) if method in NEURAL else {None}):
                raise ValueError(f"Unexpected seed selection for {method} at {mode}")
        panel[mode] = samples
    headline = panel["none"]
    write_csv(HERE / "summary.csv", rows)
    write_csv(HERE / "grouped.csv", grouped)
    write_csv(HERE / "paired.csv", pairs)
    write_csv(HERE / "sensitivity.csv", sensitivity(groups, selection["sensitivity_seeds"]))
    write_csv(HERE / "replication.csv", replication(groups, selection))
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.titlesize": 11, "axes.edgecolor": "#9fa7ad", "grid.color": "#e3e6ea",
        "grid.linewidth": .7, "figure.titlesize": 12,
    }):
        scores(headline, HERE)
        by_lead(panel, HERE)
        forecasts(panel, HERE, selection["seeds"][0])
        learning(headline, HERE)


if __name__ == "__main__":
    main()
