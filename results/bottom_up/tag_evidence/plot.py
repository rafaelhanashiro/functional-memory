"""Plot both-tag query predictions against the known next-token probabilities."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


DIRECTORY = Path(__file__).resolve().parent
TAGS = ("neither", "A", "B", "both")
COLORS = {"exp": "#216b8a", "poly4": "#ac4a23"}


def plot():
    with (DIRECTORY / "probabilities.csv").open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["query"] == "AB"]
    figure, axes = plt.subplots(1, 2, figsize=(8.0, 3.8), sharey=True, layout="constrained")
    x = np.arange(len(TAGS))
    for axis, rule, title in zip(axes, ("redundant", "independent"),
                                 ("Either match is sufficient", "Each match triples the weight"), strict=True):
        subset = {(r["model"], r["record"]): r for r in rows if r["rule"] == rule}
        for model, offset, label in (("exp", -0.16, "Exp + head RMSNorm"),
                                     ("poly4", 0.16, "Polynomial + head RMSNorm")):
            values = [float(subset[model, tag]["predicted"]) for tag in TAGS]
            axis.bar(x + offset, values, width=0.29, color=COLORS[model], label=label, zorder=2)
        targets = [float(subset["exp", tag]["target"]) for tag in TAGS]
        axis.hlines(targets, x-0.36, x+0.36, color="#222222", linewidth=2, label="True probability", zorder=3)
        axis.set_xticks(x, ["Neither", "A only", "B only", "Both"])
        axis.set_ylim(0, max(0.64, max(float(r["predicted"]) for r in rows) + .04))
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        axis.set_title(title, fontsize=12)
        axis.grid(axis="y", color="#d9e0e5", linewidth=.6, zorder=0)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean probability of the record’s value")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    figure.suptitle("What does the model predict when the query asks for A and B?", fontsize=13)
    figure.savefig(DIRECTORY / "answer_probabilities.png", dpi=180, metadata={"Software": "Matplotlib"})
    plt.close(figure)


if __name__ == "__main__":
    plot()
