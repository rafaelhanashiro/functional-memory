"""Compare the same 336 → 96 predictors across the benchmark and a later period."""
from __future__ import annotations

from .plot import BASELINES, HERE, NEURAL, ROOT, STYLE, describe, load_runs, save, write_csv

import itertools
import json
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import yaml


MODES = {"none": "Levels", "residual": "Predict change", "last": "Center + predict change"}
PERIODS = {"test": "ETTh1 test", "holdout": "ETTh1 later", "transfer": "ETTh2 transfer"}


def collect(selection):
    _, groups = load_runs(selection, ROOT)
    entry, = [item for item in selection["runs"] if item["role"] == "temporal_holdout"]
    run = ROOT / selection["study"] / "runs" / entry["run_id"]
    if json.loads((run / "record.json").read_text())["status"] != "complete":
        raise ValueError("Temporal evaluation is incomplete")
    evaluation = json.loads((run / "completion.json").read_text())
    recipe = yaml.safe_load((run / "config.yaml").read_text())
    parent_runs = {r["run_id"]: r for r in selection["runs"]}
    reference = parent_runs[recipe["reference"]["run_id"]]
    if reference["role"] != "baseline" or (reference["context"], reference["horizon"]) != (336, 96):
        raise ValueError("Incompatible holdout reference")
    if evaluation["holdout_windows"] != 2925 or evaluation["transfer_windows"] != 2785:
        raise ValueError("Unexpected number of forecast origins")
    panel = {}
    for method in BASELINES:
        standard = groups[(336, 96), method][None]
        later = evaluation["baselines"][method]
        panel[None, method, None] = scores(standard, later, evaluation["transfer_baselines"][method])
    for later in evaluation["forecasts"]:
        entry = parent_runs[later["run_id"]]
        mode, method, seed = later["centering"], later["mechanism"], later["seed"]
        if (entry["centering"], entry["mechanism"], entry["seed"]) != (mode, method, seed):
            raise ValueError("Parent run and holdout disagree")
        if later["config_sha256"] != entry["sources"]["config.yaml"]["sha256"]:
            raise ValueError("Parent config changed")
        standard = groups[(336, 96, 1, mode, 0.001), method][seed]
        if standard["best_step"] != later["best_step"] or (mode, method, seed) in panel:
            raise ValueError("Checkpoint or coordinate mismatch")
        panel[mode, method, seed] = scores(standard, later, later["transfer"])
    expected = set(itertools.product(MODES, NEURAL, selection["seeds"]))
    if set(key for key in panel if key[0]) != expected:
        raise ValueError("Incomplete temporal panel")
    return panel, evaluation["split_statistics"]


def scores(standard, later, transfer):
    return {"test": {metric: standard[f"test_{metric}"] for metric in ("mse", "mae")},
            "holdout": later, "transfer": transfer}


def summarize(panel, seeds):
    rows, paired = [], []
    for mode in [*MODES, None]:
        for method in NEURAL if mode else BASELINES:
            keys = seeds if mode else [None]
            for period in PERIODS:
                samples = [panel[mode, method, s][period] for s in keys]
                row = dict(period=period, centering=mode, mechanism=method, count=len(samples))
                for metric in ("mse", "mae"):
                    row.update(describe([a[metric] for a in samples], metric))
                rows.append(row)
                if mode is None:
                    continue
                controls = [(None, "linear"), (None, "last")]
                if method in ("static", "query"):
                    controls.extend([(mode, "softmax"), (mode, "exp")])
                if mode != "none":
                    controls.append(("none", method))
                if mode == "last":
                    controls.append(("residual", method))
                for control_mode, control in controls:
                    others = [panel[control_mode, control, s if control_mode else None][period] for s in keys]
                    pair = dict(period=period, centering=mode, mechanism=method,
                                control_centering=control_mode, control=control, n=len(keys))
                    for metric in ("mse", "mae"):
                        diff = [a[metric] - b[metric] for a, b in zip(samples, others, strict=True)]
                        pair.update(describe(diff, f"{metric}_delta"))
                        pair[f"{metric}_wins"] = int(np.sum(np.asarray(diff) < 0))
                    disjoint = None
                    if period != "test":
                        disjoint = np.mean([np.subtract(a["disjoint_mse"], b["disjoint_mse"])
                                            for a, b in zip(samples, others, strict=True)], axis=0)
                    pair["disjoint_windows"] = None if disjoint is None else len(disjoint)
                    pair["disjoint_wins"] = None if disjoint is None else int((disjoint < 0).sum())
                    paired.append(pair)
    return rows, paired


def plot(rows, stats):
    fig = plt.figure(figsize=(14.5, 7.8), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 2.5], wspace=.03, hspace=.12)
    history = fig.add_subplot(grid[0, :])
    colors = ["#eef2f6", "#f7f1df", "#ede9fe", "#dff4ec"]
    periods = {"train": "Train", "val": "Validation", "test": "Test", "holdout": "Later"}
    for (period, title), color in zip(periods.items(), colors, strict=True):
        sample = stats[period]
        start, end = sample["start"] / 24, sample["stop"] / 24
        history.axvspan(start, end, color=color, zorder=0)
        days = np.arange(len(sample["daily_mean"])) + start
        history.plot(days, sample["daily_mean"], color="#34465b", lw=.85)
        history.hlines(sample["mean"], start, end, color="#34465b", lw=1.4, ls="--")
        history.text((start + end) / 2, .94, f"{title}   {sample['mean']:+.2f}",
                     transform=history.get_xaxis_transform(), ha="center", va="top",
                     fontsize=9, bbox=dict(fc=color, ec="none", pad=1.5))
    history.set(xlim=(0, stats["holdout"]["stop"] / 24), xlabel="Days since the first observation",
                ylabel="Daily mean OT\n(train SD units)")
    lo, hi = history.get_ylim()
    history.set_ylim(lo, hi + (hi - lo) * .2)
    history.set_title("Hourly oil temperature on ETTh1   ·   Dashed lines show the mean in each period",
                      loc="left", weight="bold", fontsize=11)
    for col, (period, title) in enumerate(PERIODS.items()):
        ax = fig.add_subplot(grid[1, col])
        subset = {(r["centering"], r["mechanism"]): r for r in rows if r["period"] == period}
        ridge = subset[None, "linear"]["mse_mean"]
        ax.axvline(ridge, color=STYLE["linear"][1], lw=1.1, ls=":", alpha=.85)
        ticks, labels = [], []
        for i, mode in enumerate([*MODES, None]):
            origin = 5.6 * i
            ax.text(0, origin, MODES.get(mode, "Baselines"), transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=9, weight="bold", color="#34465b",
                    bbox=dict(fc="white", ec="none", pad=.5))
            for j, method in enumerate(NEURAL if mode else BASELINES):
                pos = origin + 1 + j
                ticks.append(pos)
                label, color, _ = STYLE[method]
                labels.append(label)
                row = subset[mode, method]
                ax.errorbar(row["mse_mean"], pos, xerr=row["mse_sd"], fmt="o", color=color,
                            ms=5.5, capsize=2.2, lw=1.25, zorder=4)
                ax.text(1.02, pos, f"{row['mse_mean']:.4f}", va="center", ha="left",
                        color=color, fontsize=9, transform=ax.get_yaxis_transform())
        ax.set_yticks(ticks, labels, fontsize=9)
        ax.set(xlabel="Mean squared error", ylim=(ticks[-1] + .75, -.7), xlim=(0, None))
        ax.set_title(title, weight="bold", loc="left", fontsize=11)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="x", color="#dfe5ec", lw=.65)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    fig.supxlabel("336 h → 96 h   ·   Points and whiskers show mean ± 1 SD across seeds. "
                  "Each panel has its own MSE scale in ETTh1 training units. Dotted lines mark ridge.", fontsize=9)
    save(fig, HERE, "temporal")


def main():
    selection = yaml.safe_load((HERE / "selection.yaml").read_text())
    panel, stats = collect(selection)
    rows, paired = summarize(panel, selection["seeds"])
    write_csv(HERE / "temporal.csv", rows)
    write_csv(HERE / "temporal_pairs.csv", paired)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True}):
        plot(rows, stats)


if __name__ == "__main__":
    main()
