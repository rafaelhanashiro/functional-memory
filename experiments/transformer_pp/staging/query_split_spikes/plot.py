"""Separate the effects of each archived update from a continuation changing only 598."""
import json
import math
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from scaffolds.records.selections import verify_pinned_runs

HERE = Path(__file__).resolve().parent
ROOT = next(parent for parent in HERE.parents if (parent / "scaffolds").is_dir())
FIGURE = "query_split_spikes.png"
VARIANTS = (
    ("coefficients_only", "Coefficients only", "#96a9b2"),
    ("backbone_only", "Backbone only", "#c0833b"),
    ("full", "Full update", "#244a6b"),
    ("alternative_backbone_with_actual_coefficients",
     "Starting coefficients for\nbackbone gradients", "#16836f"),
    ("backbone_without_row", "Block one head gradient\nat one token", "#7161a6"),
)


def changes(attribution, continuation, removal, updates, steps):
    """Exponentiate each validation NLL before taking the two signed differences."""
    def selected(rows, event, requested):
        matches = [r for r in rows if r["event"] == event and r["update"] in requested]
        if [r["update"] for r in matches] != requested:
            raise ValueError(f"Expected one {event} per selected update in order")
        return matches

    replay = selected(attribution, "attribution", updates)
    pairs = selected(continuation, "paired_validation", steps)
    masked = selected([dict(r, update=r["target"]["update"]) for r in removal], "head_removal", updates)
    deltas = []
    for row, ablation in zip(replay, masked, strict=True):
        losses = dict(row["factorial_nll"], backbone_without_row=ablation["without_row"]["validation_loss"])
        if (losses["before"] != ablation["before_nll"]
                or abs(losses["full"] - ablation["control"]["validation_loss"]) > 1.e-6):
            raise ValueError("Unmasked control differs from the archived replay")
        deltas.append([math.exp(losses[name]) - math.exp(losses["before"]) for name, _, _ in VARIANTS])
    saved = [math.exp(r["original_nll"]) - math.exp(r["changed_nll"]) for r in pairs]
    return np.array(deltas), np.array(saved)


def _panel(ax, title, subtitle, values):
    ax.text(0, 1.17, title, transform=ax.transAxes, fontsize=14, weight="bold", color="#193142")
    ax.text(0, 1.055, subtitle, transform=ax.transAxes, fontsize=10, color="#435863")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=9, colors="#435863")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e4eaed", lw=.75)
    ax.axhline(0, color="#768a94", lw=.9, zorder=.8)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    low, high = min(0, values.min()), max(0, values.max())
    pad = .12 * (high-low)
    ax.set_ylim(low-pad, high+pad)


def _bars(ax, x, values, width, color, label=None):
    bars = ax.bar(x, values, width, color=color, edgecolor=color, linewidth=.7, label=label)
    ax.bar_label(bars, labels=[f"{v:+.3f}".replace("-", "−") for v in values],
                 padding=4, fontsize=8.5, color="#193142", bbox=dict(facecolor="white", edgecolor="none", pad=.4))


def draw(destination, updates, steps, deltas, saved):
    fig, (left, right) = plt.subplots(1, 2, figsize=(14.1, 4.9))
    fig.subplots_adjust(left=.045, right=.985, top=.8, bottom=.29, wspace=.14)
    _panel(left, "Independent replays of the two spikes",
           "Change in validation PPL from just before each update", deltas)
    x = np.arange(len(updates))
    for i, (_, label, color) in enumerate(VARIANTS):
        _bars(left, x + (i-2)*.175, deltas[:, i], .15, color, label)
    left.set_xticks(x, [f"Update {u}" for u in updates])
    left.legend(loc="upper left", bbox_to_anchor=(0, -.18), frameon=False, ncols=3, fontsize=8.8,
                borderaxespad=0, handlelength=1.1, handletextpad=.5, columnspacing=1.3)

    _panel(right, "Changing only update 598",
           "Validation PPL saved (original replay − changed run)", saved)
    x = np.arange(len(steps))
    _bars(right, x, saved, .65, np.where(saved >= 0, "#16836f", "#bd6548"))
    right.set_xticks(x, [f"{s:,}" for s in steps])
    right.text(0, -.205, "At 598 the changed run used starting coefficients for all four\n"
               "backbone gradients. Neither continuation repeated the spike at 603.", transform=right.transAxes, va="top",
               fontsize=9, linespacing=1.5, color="#435863")
    fig.savefig(destination, dpi=160, bbox_inches="tight", pad_inches=.16, metadata={"Software": "Matplotlib"})
    plt.close(fig)


def render(destination=HERE / FIGURE):
    selection = yaml.safe_load((HERE / "selection.yaml").read_text())
    settings = selection["settings"]
    updates = settings["independent_attribution_updates"]
    steps = settings["paired_steps"] + settings["comparison_steps"]
    replay, paired, masked = (next(r for r in selection["runs"] if r["role"] == role)
                      for role in ("split_spike_replay", "split_backbone_intervention", "head_removal"))
    verify_pinned_runs(ROOT, [replay, paired, masked])

    def records(run):
        path = ROOT / run["sources"]["metrics.jsonl"]["path"]
        return [json.loads(line) for line in path.read_text().splitlines()]

    deltas, saved = changes(records(replay), records(paired), records(masked), updates, steps)
    draw(destination, updates, steps, deltas, saved)


if __name__ == "__main__":
    render()
