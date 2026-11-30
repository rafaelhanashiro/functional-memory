"""Draw score alignment across matched lookup orders for the two mixed-order models."""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


DIRECTORY = Path(__file__).resolve().parent
MODELS = {
    "mixed-softmax": ("Softmax", "#176b91", "o", -0.16),
    "mixed-poly4": ("Degree-four polynomial", "#ae4824", "D", 0.16),
}
PANELS = {"within_pair": "Second lookup token → first", "target_value": "Answer cue → correct stored value"}


def plot(heads_path, output):
    data = {(model, interaction): {} for model in MODELS for interaction in PANELS}
    with heads_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            series = (row["label"], row["interaction"])
            if series not in data:
                continue
            key = (int(row["layer"]), int(row["head"]))
            if key in data[series]:
                raise ValueError(f"Duplicate head {key} in {series}")
            text = row["signed_alignment"]
            data[series][key] = float(text) if text else math.nan
    heads = sorted(next(iter(data.values())))
    if not heads or any(sorted(values) != heads for values in data.values()):
        raise ValueError("Both selected mixed-order models must have complete, matched head measurements")

    figure, axes = plt.subplots(1, 2, figsize=(9.7, 6.05), sharey=True)
    figure.subplots_adjust(left=0.125, bottom=0.16, right=0.97, top=0.80, wspace=0.16)
    figure.text(0.03, 0.962, "Do attention scores reverse when the lookup pair is swapped?",
                fontsize=16, fontweight="bold", va="top")
    handles = [Line2D([], [], label=label, marker=marker, color=color, linestyle="none", markersize=6)
               for label, color, marker, _ in MODELS.values()]
    figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.022, 0.915),
                  ncol=2, frameon=False, handletextpad=0.2, columnspacing=1.3)
    for axis, (interaction, title) in zip(axes, PANELS.items(), strict=True):
        axis.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=9)
        axis.set_xlim(-1.045, 1.045)  # Room for markers centered on either endpoint.
        axis.set_xticks([-1, -0.5, 0, 0.5, 1], ["−1", "−0.5", "0", "+0.5", "+1"])
        axis.set_ylim(len(heads) - 0.4, -0.6)
        axis.set_yticks(range(len(heads)), [f"L{layer}   H{head}" for layer, head in heads])
        axis.tick_params(length=0, labelsize=9, pad=5)
        axis.spines[:].set_visible(False)
        axis.grid(axis="x", color="#dce0e4", linewidth=0.8)
        axis.axvline(0, color="#9ba5ae", linewidth=1)
        for index in range(1, len(heads)):
            if heads[index][0] != heads[index-1][0]:
                axis.axhline(index - 0.5, color="#dce0e4", linewidth=0.8)
        for model, (_, color, marker, offset) in MODELS.items():
            values = data[(model, interaction)]
            positions = [i + offset for i in range(len(heads))]
            axis.scatter([values[key] for key in heads], positions, s=30, color=color,
                         marker=marker, zorder=3)
            for key, y in zip(heads, positions, strict=True):
                if math.isnan(values[key]):
                    axis.text(0.5, y, "undefined", transform=axis.get_yaxis_transform(),
                              color=color, ha="center", va="center", fontsize=8)
    figure.text(0.55, 0.080, "Paired score alignment    ·    −1 = equal and opposite    ·    +1 = identical",
                ha="center", fontsize=10)
    figure.text(0.55, 0.034, "Mixed-order training. Each row is one layer and head (zero-based).",
                ha="center", fontsize=9, color="#49535b")
    figure.savefig(output, dpi=180, metadata={"Software": "Matplotlib"})
    plt.close(figure)


if __name__ == "__main__":
    plot(DIRECTORY / "heads.csv", DIRECTORY / "score_alignment.png")
