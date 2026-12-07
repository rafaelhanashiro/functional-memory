"""Plot the original static model's coefficient changes and weights at fixed scores."""

import json
import math
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import CenteredNorm
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from scaffolds.records.selections import verify_pinned_runs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]


def summarize(effective, taylor, powers):
    """Average coefficient changes by degree, but evaluate weights before pooling heads."""
    coefficients = np.asarray(effective, dtype=np.float64).reshape(-1, len(taylor))
    changes = 100 * (coefficients.mean(axis=0) / taylor - 1)
    return changes, np.median(coefficients @ powers, axis=0)


def measurements(run, scores):
    files = {name: ROOT / item["path"] for name, item in run["sources"].items()}
    model = yaml.safe_load(files["config.yaml"].read_text())["model"]
    if model["attention_coefficient_initialization"] != "taylor":
        raise ValueError("The plot requires Taylor initialization")
    shape = (model["num_layers"], model["num_heads"], model["attention_degree"] + 1)
    orders = np.arange(shape[-1])
    taylor = 1 / np.array([math.factorial(r) for r in range(shape[-1])])
    powers = np.asarray(scores, dtype=np.float64) ** orders[:, None]
    snapshots = {0: summarize(taylor, taylor, powers)}
    with files["metrics.jsonl"].open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["event"] != "validation":
                continue
            step = row["step"]
            effective = row["attention_diagnostics"]["coefficients"]["effective"]
            if step <= next(reversed(snapshots)) or np.shape(effective) != shape:
                raise ValueError(f"Invalid coefficient snapshot at update {step}")
            snapshots[step] = summarize(effective, taylor, powers)
    if next(reversed(snapshots)) != json.loads(files["completion.json"].read_text())["final_step"]:
        raise ValueError("Missing terminal coefficients")
    return snapshots, shape[0] * shape[1]


def render(destination):
    selection = yaml.safe_load((HERE / "selection.yaml").read_text())
    run, = (run for run in selection["runs"] if run["role"] == "learned_static")
    verify_pinned_runs(ROOT, [run])
    settings = selection["settings"]
    scores, shown = settings["scores"], settings["coefficient_steps"]
    snapshots, heads = measurements(run, scores)
    steps = list(snapshots)
    grid = np.stack([snapshots[step][0] for step in shown])
    medians = np.stack([weights for _, weights in snapshots.values()])

    fig, (heatmap, curves) = plt.subplots(1, 2, figsize=(11.9, 4.8), width_ratios=[1.23, 1])
    fig.subplots_adjust(left=.087, right=.965, bottom=.242, top=.755, wspace=.29)
    fig.text(.025, .932, "What did the static polynomial learn?", fontsize=19, weight="bold")

    heatmap.set_title("Change from Taylor by degree", loc="left", size=13, weight="bold", pad=12)
    heatmap.imshow(grid, aspect="auto", cmap="RdBu", norm=CenteredNorm())
    contrast_threshold = .6 * np.max(abs(grid))
    for (row, order), value in np.ndenumerate(grid):
        label = f"{value:+.0f}%" if abs(value) >= .5 else "0%"
        heatmap.text(order, row, label, ha="center", va="center", fontsize=9,
                     color="white" if abs(value) > contrast_threshold else "#172d37")
    heatmap.set_xticks(np.arange(grid.shape[1]))
    heatmap.set_yticks(np.arange(len(shown)), [f"{step:,}" for step in shown])
    heatmap.set(xlabel="Polynomial degree", ylabel="Optimizer update")
    heatmap.tick_params(length=0)
    heatmap.spines[:].set_visible(False)

    curves.set_title("Weight assigned to a fixed score", loc="left", size=13, weight="bold", pad=12)
    curves.axhline(0, color="#6e7c83", lw=.9)
    for score, values, color in zip(scores, medians.T, ["#207695", "#aa5c1e", "#61488b"], strict=True):
        curves.plot(steps, values, color=color, lw=2.4)
        curves.annotate(f"$s={score:g}$", (steps[-1], values[-1]), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=10, color=color)
    curves.set(xlabel="Optimizer update", ylabel="Median weight across heads",
               xlim=(-.02 * steps[-1], 1.15 * steps[-1]))
    curves.set_xticks([0, 2500, 5000, 7500])
    curves.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    curves.yaxis.set_major_locator(MaxNLocator(nbins=8))
    curves.margins(y=.06)
    curves.grid(color="#e3e8eb", lw=.65, axis="y")
    curves.set_axisbelow(True)
    curves.spines[["top", "right", "left"]].set_visible(False)
    curves.spines["bottom"].set_color("#adbbc1")
    curves.tick_params(length=0)
    fig.text(.026, .075, f"Each cell gives the percent change in the mean coefficient across {heads} layer–head pairs, "
             "relative to Taylor initialization.", size=9, color="#435863")
    fig.text(.026, .030, f"The curves show the median weight across the same {heads} heads in the original static run.",
             size=9, color="#435863")
    fig.savefig(destination, dpi=160, bbox_inches="tight", pad_inches=.16, metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    render(HERE / "static_coefficient_dynamics.png")
