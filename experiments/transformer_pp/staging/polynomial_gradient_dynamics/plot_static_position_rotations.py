"""Plot native post-RMSNorm head-output rotation by the number of visible keys."""
import json
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scaffolds.records.selections import verify_pinned_runs


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def render(destination):
    selection = yaml.safe_load((HERE / "selection.yaml").read_text())
    (entry,) = [run for run in selection["runs"] if run["role"] == "static_position_rotations"]
    verify_pinned_runs(ROOT, [entry])
    with (ROOT / entry["sources"]["metrics.jsonl"]["path"]).open() as stream:
        measured = [json.loads(line) for line in stream]
    by_position = sorted(
        (r for r in measured if r["space"] == "normalized" and r["group"] not in {"all", "later"}),
        key=lambda r: r["start_position"],
    )
    if (by_position[0]["start_position"] != 0 or by_position[-1]["end_position"] != 2047
            or any(a["end_position"] + 1 != b["start_position"] for a, b in zip(by_position, by_position[1:]))):
        raise ValueError("Expected disjoint context-length groups covering the full sequence")
    labels = []
    for row in by_position:
        first, last = row["start_position"] + 1, row["end_position"] + 1
        labels.append(f"{first:,}" if first == last else f"{first:,}–{last:,}")
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 4.9))
    fig.subplots_adjust(left=.105, right=.98, bottom=.29, top=.76)
    fig.text(.105, .924, "How far did attention heads rotate on update 7,501?",
             fontsize=17, weight="bold", color="#182735")
    fig.text(.105, .851, "Learned static polynomial   ·   Unclipped update   ·   256 sequences, 15 layers, 14 heads",
             fontsize=10, color="#465967")

    ax.set_yscale("log")
    maximum = [row["max_deg"] for row in by_position]
    for key, label, color, style in [
        ("p50", "Median", "#285777", "-"), ("p99", "99th percentile", "#258779", "--"),
        ("p99.9", "99.9th percentile", "#b45b18", "-."),
    ]:
        ax.plot(x, [row["quantiles_deg"][key] for row in by_position], label=label,
                color=color, lw=2.1, ls=style, marker=".", ms=6)
    ax.scatter(x, maximum, label="Maximum", facecolors="white", edgecolors="#363346",
               linewidths=1.15, marker="D", s=25, zorder=3)
    ax.grid(axis="y", color="#e1e7ea", lw=.7)
    ax.axhline(90, zorder=1, lw=.85, ls=":", color="#788790")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#afbbc2")
    ax.set_xticks(x, labels, rotation=24, ha="right", rotation_mode="anchor", fontsize=9)
    ax.set_xlim(-.27, len(x)-.68)
    ticks = [.1, .3, 1, 3, 10, 30, 90, 180]
    ax.set_yticks(ticks, [f"{v:g}°" for v in ticks])
    ax.set_ylim(min(.16, .8 * min(r["quantiles_deg"]["p50"] for r in by_position)), 235)
    ax.set_xlabel("Visible keys (including the current token)", fontsize=10)
    ax.set_ylabel("Angle across the update", fontsize=10)
    ax.tick_params(length=3, color="#9ca9b1")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.53, .005),
               ncol=4, frameon=False, fontsize=9)
    fig.text(.105, .113, "Each angle compares the same head and input before and after the update, after head RMSNorm.",
             fontsize=9, color="#465967")
    fig.text(.105, .072, "Each position contributes 53,760 observations. Wider groups include more observations in their maximum.",
             fontsize=9, color="#465967")
    fig.savefig(destination, dpi=170, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    render(HERE / "static_position_rotations.png")
