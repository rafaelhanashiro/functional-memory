"""Plot the learned static polynomial evaluated at three fixed negative scores."""

import json
import math
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scaffolds.records.selections import verify_pinned_runs


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ROLES = ("learned_static_parent", "static_dynamics")
LABELS = ("Original run", "Instrumented repeat")


def head_weights(effective, scores):
    """Evaluate each head before taking any summary across heads."""
    coefficients = np.asarray(effective, dtype=np.float64)
    heads = coefficients.reshape(-1, coefficients.shape[-1])
    powers = np.asarray(scores, dtype=np.float64) ** np.arange(heads.shape[1])[:, None]
    return heads @ powers


def trajectory(run, root, scores, threshold_fraction):
    sources = run["sources"]
    model = yaml.safe_load((root / sources["config.yaml"]["path"]).read_text())["model"]
    shape = (model["num_layers"], model["num_heads"], model["attention_degree"] + 1)
    if (shape != (15, 14, 9) or model["attention_coefficient_initialization"] != "taylor"
            or model["attention_coefficient_scale"] != "factorial"):
        raise ValueError(f"Unexpected static polynomial recipe for {run['run_id']}")
    initial = [1 / math.factorial(order) for order in range(shape[-1])]
    steps = [0]
    medians = [head_weights(initial, scores)[0]]
    with (root / sources["metrics.jsonl"]["path"]).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["event"] != "validation":
                continue
            effective = row["attention_diagnostics"]["coefficients"]["effective"]
            if np.shape(effective) != shape or row["step"] <= steps[-1]:
                raise ValueError(f"Invalid validation snapshot for {run['run_id']} at {row['step']}")
            # The recorded effective coefficients already include the factorial scaling.
            weights = head_weights(effective, (*scores, 0))
            medians.append(np.median(weights[:, :-1], axis=0))
            steps.append(row["step"])
    completion = json.loads((root / sources["completion.json"]["path"]).read_text())
    if len(steps) < 2 or steps[-1] != completion["final_step"]:
        raise ValueError(f"Missing final validation for {run['run_id']}")
    at_minus_four, at_zero = weights[:, scores.index(-4)], weights[:, -1]
    threshold = threshold_fraction * np.abs(at_zero)
    small = np.count_nonzero(np.abs(at_minus_four) < threshold)
    negative = np.count_nonzero(at_minus_four < -threshold)
    return np.asarray(steps), np.asarray(medians), (small, negative, len(threshold))


def render(destination):
    selection = yaml.safe_load((HERE / "selection.yaml").read_text())
    runs = {run["role"]: run for run in selection["runs"]}
    verify_pinned_runs(ROOT, [runs[role] for role in ROLES])
    settings = selection["settings"]["negative_score_trajectories"]
    scores = settings["scores"]
    fraction = settings["near_zero_fraction_of_intercept"]
    series = [trajectory(runs[role], ROOT, scores, fraction) for role in ROLES]
    fig, axes = plt.subplots(1, len(scores), figsize=(8.6, 3.55), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.23, top=0.70, wspace=0.33)
    fig.text(0.085, 0.94, "Learned static attention at fixed negative scores",
             fontsize=15, fontweight="bold", va="center")
    fig.text(0.085, 0.85, "Median pre-RMSNorm weight across 210 layer–head pairs",
             fontsize=10, color="#444444", va="center")
    colors = ("#155780", "#B44F22")
    for j, (ax, score) in enumerate(zip(axes, scores, strict=True)):
        ax.grid(axis="y", color="#e3e6e8", linewidth=0.7)
        ax.axhline(0, color="#81878a", linewidth=0.9)
        for (steps, medians, _), label, color, style in zip(
                series, LABELS, colors, ("-", "--"), strict=True):
            ax.plot(steps, medians[:, j], label=label, color=color, ls=style, lw=2.1)
        ax.plot(0, series[0][1][0, j], "D", color="#24282b", markersize=3.8,
                label="Taylor initialization", clip_on=False)
        ax.set_title(f"Score = −{abs(score):g}", fontsize=11, pad=5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#a2a6a8")
        ax.tick_params(axis="both", labelsize=9, length=3, color="#81878a")
        ax.set_xlim(-130, series[0][0][-1] + 80)
        ax.set_xticks([0, 2500, 5000, 7500], ["0", "2.5k", "5k", "7.5k"])
    axes[0].set_ylabel("Polynomial weight", fontsize=10)
    fig.supxlabel("Optimizer step", fontsize=10, y=0.11)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(0.5, 0), ncol=3, frameon=False, fontsize=9)
    fig.savefig(destination, dpi=180, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)
    for role, (steps, _, (small, negative, total)) in zip(ROLES, series, strict=True):
        print(f"{runs[role]['run_id']} at step {steps[-1]} "
              f"({len(steps) - 1} validations plus Taylor initialization): "
              f"|P(-4)| < {fraction:g} |P(0)| in {small}/{total} heads; "
              f"P(-4) < -{fraction:g} |P(0)| in {negative}/{total} heads")


if __name__ == "__main__":
    render(HERE / "negative_score_trajectories.png")
