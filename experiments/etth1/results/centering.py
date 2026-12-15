"""Pair ETTh1 forecasts across representations, attention mechanisms and ridge."""

from __future__ import annotations

from .plot import HERE, NEURAL, ROOT, SETTINGS, STYLE, describe, load_runs, save, write_csv

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import yaml


def comparisons(groups, task):
    """Pair each contrast by seed. Ridge has one fixed forecast for the whole task."""
    rows, differences = [], {}
    settings = sorted({key for key, _ in groups
                       if len(key) == len(SETTINGS) and key[:2] == task and key[3] != "none"})
    for key in settings:
        levels = (*key[:3], "none", key[4])
        residual = (*key[:3], "residual", key[4])
        for method in NEURAL:
            samples = groups.get((key, method), {})
            controls = {"levels": groups.get((levels, method), {})}
            if key[3] == "last" and residual in settings:
                controls["residual"] = groups.get((residual, method), {})
            if method != "softmax":
                controls["same_setting_softmax"] = groups.get((key, "softmax"), {})
            controls["ridge"] = groups.get((task, "linear"), {})
            for control, reference in controls.items():
                seeds = sorted(samples if control == "ridge" else samples.keys() | reference.keys())
                pairs = {}
                for seed in seeds:
                    ref = reference.get(None if control == "ridge" else seed)
                    if samples.get(seed) and ref:
                        pairs[seed] = (samples[seed], ref)
                row = dict(zip(SETTINGS, key))
                row.update(mechanism=method, control=control, selected=len(seeds), n_pairs=len(pairs),
                           seeds=" ".join(map(str, pairs)),
                           unpaired_seeds=" ".join(str(s) for s in seeds if s not in pairs))
                for metric in ("test_mse", "test_mae"):
                    delta = [a[metric] - b[metric] for a, b in pairs.values()]
                    row[metric + "_mean"] = np.mean([a[metric] for a, _ in pairs.values()]) if pairs else None
                    row[metric + "_control_mean"] = np.mean([b[metric] for _, b in pairs.values()]) if pairs else None
                    row.update(describe(delta, metric + "_delta"))
                    row[metric + "_wins"] = sum(d < 0 for d in delta) if pairs else None
                    if metric == "test_mse":
                        differences[key, method, control] = (delta, len(seeds))
                rows.append(row)
    return rows, differences


def figure(differences, key, directory):
    """The last two panels share a finer scale to show differences among centered models."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained", sharey=True)
    axes[2].sharex(axes[1])
    panels = (("levels", "Same model forecasting levels"),
              ("same_setting_softmax", "Centered softmax"), ("ridge", "Linear ridge"))
    counts = set()
    for ax, (control, title) in zip(axes, panels):
        ax.axvline(0, color="#606974", lw=1, zorder=1)
        ax.set_title(title)
        ax.grid(axis="x")
        ax.margins(x=.08)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        for i, method in enumerate(NEURAL):
            if method == "softmax" and control == "same_setting_softmax":
                ax.text(0, i, "Reference", ha="center", va="center", color="#52525b",
                        fontsize=9, bbox=dict(facecolor="white", edgecolor="none", pad=2))
                continue
            delta, selected = differences[key, method, control]
            counts.add(len(delta))
            if not delta:
                ax.text(.5, i, "No complete pairs", transform=ax.get_yaxis_transform(),
                        ha="center", va="center", color="#98392f")
                continue
            mean = np.mean(delta)
            color = STYLE[method][1]
            ax.hlines(i + .12, 0, mean, color=color, lw=2, alpha=.45)
            ax.scatter(delta, i + np.linspace(-.31, -.06, len(delta)), color=color,
                       edgecolor="white", lw=.5, s=26, alpha=.75, zorder=3)
            ax.scatter(mean, i + .12, color=color, marker="D", edgecolor="white", lw=.8, s=64, zorder=4)
            label = f"{mean:+.4f}"
            if len(delta) != selected:
                label += f"\n({len(delta)}/{selected})"
            ax.text(1.03, i, label, va="center", transform=ax.get_yaxis_transform(),
                    color="#27272a", fontsize=9)
    axes[0].set_yticks(range(len(NEURAL)), [STYLE[m][0] for m in NEURAL])
    axes[0].set_ylim(len(NEURAL) - .5, -.5)
    fig.suptitle(f"ETTh1   ·   {key[0]} h → {key[1]} h   ·   Test MSE with last-value centering minus each control")
    count = f" ({next(iter(counts))} per contrast)" if len(counts) == 1 else ""
    fig.supxlabel(f"Dots show individual seeds{count}. Diamonds show means. "
                  "Negative differences favor the centered model in that row.", fontsize=9)
    save(fig, directory, "centering")


def main():
    selection = yaml.safe_load((HERE / "selection.yaml").read_text())
    primary = tuple(selection["primary"][k] for k in SETTINGS)
    if primary != (336, 96, 1, "none", .001):
        raise ValueError("Unexpected primary ETTh1 settings")
    _, groups = load_runs(selection, ROOT)
    rows, differences = comparisons(groups, primary[:2])
    key = (*primary[:3], "last", primary[4])
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.titlesize": 11, "axes.edgecolor": "#9fa7ad", "grid.color": "#e3e6ea",
        "grid.linewidth": .7, "figure.titlesize": 12,
    }):
        figure(differences, key, HERE)
    write_csv(HERE / "centering.csv", rows)


if __name__ == "__main__":
    main()
