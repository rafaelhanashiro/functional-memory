"""Select one ETTh1 forecast recipe per mechanism by mean best-epoch validation MSE."""
from __future__ import annotations

from itertools import product

from .plot import HERE, NEURAL, ROOT, STYLE, describe, load_runs, save, write_csv
from .temporal import MODES

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np
import yaml


AXES = ("centering", "patch_len", "learning_rate")
TEST = ("test_mse", "test_mae")
METRICS = ("best_val_mse", "terminal_val_mse", *TEST)


def collect(rows, selection):
    """Require the declared grid in full, including the same ten seeds at every cell."""
    grid, seeds = selection["grid"], selection["seeds"]
    task = (grid["context"], grid["horizon"])
    if (task != (336, 96) or grid["selection_metric"] != "mean_best_val_mse"
            or grid["centering"] != ["none", "residual", "last"] or grid["patch_len"] != [1, 8]
            or grid["learning_rate"] != [.001, .0001] or tuple(selection["mechanisms"]) != NEURAL
            or len(seeds) != 10 or len(set(seeds)) != 10):
        raise ValueError("Unexpected ETTh1 grid, tie-break order, mechanisms or seeds")
    recipes = list(product(*(grid[k] for k in AXES)))
    expected = set(product(NEURAL, recipes, seeds))
    panel, ridge = {}, None
    for row in rows:
        if (row["context"], row["horizon"]) != task:
            continue
        baseline = row["role"] == "baseline"
        if baseline and row["mechanism"] != "linear":
            continue
        if row["status"] != "complete" or any(
                row[m] is None or not np.isfinite(row[m]) or row[m] < 0
                for m in (TEST if baseline else METRICS)):
            raise ValueError(f"Incomplete or invalid ETTh1 result {row['run_id']}")
        if baseline:
            if ridge is not None or row["seed"] is not None:
                raise ValueError("Expected one deterministic 336 → 96 ridge reference")
            ridge = row
            continue
        key = row["mechanism"], tuple(row[k] for k in AXES), row["seed"]
        if key not in expected or key in panel:
            raise ValueError(f"Unexpected or duplicate ETTh1 grid coordinate {key}")
        panel[key] = row
    missing = sorted(expected - panel.keys())
    if missing or ridge is None:
        raise ValueError(f"Missing {len(missing)} ETTh1 coordinates {missing[:3]}, ridge present={ridge is not None}")
    return panel, ridge, recipes


def summarize(panel, recipes, seeds):
    """Rank within a method. Stable sorting breaks ties by the declared grid order."""
    rows, chosen = [], {}
    for method in NEURAL:
        stats = {}
        for recipe in recipes:
            samples = [panel[method, recipe, seed] for seed in seeds]
            row = dict(context=336, horizon=96, mechanism=method, **dict(zip(AXES, recipe)),
                       n_seeds=len(seeds), seeds=" ".join(map(str, seeds)))
            for metric in METRICS:
                row.update(describe([s[metric] for s in samples], metric))
            stats[recipe] = row
        order = sorted(recipes, key=lambda recipe: stats[recipe]["best_val_mse_mean"])
        chosen[method] = order[0]
        for rank, recipe in enumerate(order, start=1):
            rows.append(dict(**stats[recipe], validation_rank=rank, selected=rank == 1))
    return rows, chosen


def paired(panel, ridge, chosen, seeds):
    """Compare each selected model with preceding methods and the fixed ridge forecast."""
    rows = []
    for i, method in enumerate(NEURAL):
        recipe = chosen[method]
        samples = [panel[method, recipe, seed] for seed in seeds]
        for control in (*NEURAL[:i], "ridge"):
            other = chosen.get(control)
            references = [panel[control, other, seed] if other else ridge for seed in seeds]
            row = dict(context=336, horizon=96, mechanism=method, **dict(zip(AXES, recipe)),
                       control=control, n_pairs=len(seeds), seeds=" ".join(map(str, seeds)))
            for j, axis in enumerate(AXES):
                row[f"control_{axis}"] = other[j] if other else None
            for metric in TEST:
                delta = [s[metric] - ref[metric] for s, ref in zip(samples, references, strict=True)]
                row.update(describe(delta, metric + "_delta"))
                row[metric + "_wins"] = sum(d < 0 for d in delta)
                row[metric + "_ties"] = sum(d == 0 for d in delta)
            rows.append(row)
    return rows


def figure(rows, ridge, recipes, directory):
    """Use identical cell positions and validation selections in both panels."""
    lookup = {(tuple(row[k] for k in AXES), row["mechanism"]): row for row in rows}
    cells = [[lookup[recipe, method] for method in NEURAL] for recipe in recipes]
    fig, (labels, val, test) = plt.subplots(1, 3, figsize=(13.3, 7.4), width_ratios=[3.2, 4.7, 4.7])
    fig.subplots_adjust(left=.015, right=.985, top=.805, bottom=.105, wspace=.05)
    fig.suptitle("ETTh1   ·   336 h → 96 h   ·   Mean squared error across 10 seeds", fontsize=14, y=.975)
    for ax in (labels, val, test):
        ax.set_ylim(len(recipes) - .5, -.5)
        ax.set_axis_off()
    labels.set_xlim(0, 1)
    for x, name in ((.02, "Representation"), (.64, "Patch"), (.87, "Peak LR")):
        labels.text(x, -.95, name, ha="left" if x < .5 else "center", va="center", weight="bold")
    for i, (mode, patch, rate) in enumerate(recipes):
        if i % 4 == 0:
            labels.text(.02, i + 1.5, MODES[mode].replace(" + ", " +\n"), va="center", weight="bold")
        if i % 2 == 0:
            labels.text(.64, i + .5, f"{patch} h", ha="center", va="center")
        labels.text(.87, i, f"{rate:.4f}", ha="center", va="center")
        if i % 4 == 2:
            labels.axhline(i - .5, xmin=.53, color="#d2dae0", lw=.7)
    colors = LinearSegmentedColormap.from_list("errors", ["#f3f8fa", "#b0d6e5", "#639aae"])
    for ax, metric, title in (
        (val, "best_val_mse_mean", "Validation MSE at each seed’s best epoch"),
        (test, "test_mse_mean", f"Test MSE   ·   Ridge {ridge['test_mse']:.5f}"),
    ):
        ax.set_title(title, pad=43, fontsize=12)
        ax.imshow([[r[metric] for r in line] for line in cells],
                  aspect="auto", interpolation="nearest", cmap=colors)
        for j, method in enumerate(NEURAL):
            name = STYLE[method][0].replace("Unnormalized exp", "Unnormalized\nexp")
            ax.text(j, -.95, name, ha="center", va="center", weight="bold", fontsize=9.5)
            if j:
                ax.axvline(j - .5, color="white", lw=1)
            for i, line in enumerate(cells):
                row = line[j]
                ax.text(j, i, f"{row[metric]:.5f}", ha="center", va="center", color="#142836",
                        weight="bold" if row["selected"] else "normal")
                if row["selected"]:
                    ax.add_patch(Rectangle((j - .48, i - .45), .96, .9, fill=False, lw=2.2, ec="#b3430a"))
        for i in range(1, len(recipes)):
            ax.axhline(i - .5, color="white", lw=1)
    for ax in (labels, val, test):
        for y in (3.5, 7.5):
            ax.axhline(y, color="#a0aeb9", lw=1)
    fig.text(.5, .043, "Boxes mark each method’s lowest mean validation MSE and its corresponding test result. "
             "Darker cells show higher error within each panel.", ha="center", fontsize=10)
    save(fig, directory, "grid")


def main():
    selection = yaml.safe_load((HERE / "selection.yaml").read_text())
    rows, _ = load_runs(selection, ROOT)
    panel, ridge, recipes = collect(rows, selection)
    summary, chosen = summarize(panel, recipes, selection["seeds"])
    write_csv(HERE / "grid.csv", summary)
    write_csv(HERE / "grid_paired.csv", paired(panel, ridge, chosen, selection["seeds"]))
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}):
        figure(summary, ridge, recipes, HERE)


if __name__ == "__main__":
    main()
