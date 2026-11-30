"""Plot trained degree-four kernels over the AB-query value-key scores each head encountered."""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import yaml

from scaffolds.records.selections import verify_pinned_runs
from scaffolds.transformer.attention.unnormalized import initial_coefficients


DIRECTORY = Path(__file__).resolve().parent
COLORS = {"redundant": "#176f75", "independent": "#ac4a23"}


def selected_heads():
    root = DIRECTORY.parents[2]
    selection = yaml.safe_load((DIRECTORY / "selection.yaml").read_text())
    study = Path(selection["study"]).name
    runs = [dict(entry, study=study) for entry in selection["runs"] if entry["model"] == "poly4"]
    verify_pinned_runs(root, runs)
    by_rule = {}
    for entry in runs:
        rule, run_id = entry["rule"], entry["run_id"]
        raw = (root / "experiments" / study / "runs" / run_id / "tag_probe.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry.get("probe_sha256"):
            raise ValueError(f"Missing or stale probe pin for {run_id}")
        probe = json.loads(raw)
        if rule in by_rule or (probe["rule"], probe["run_id"]) != (rule, run_id):
            raise ValueError(f"Unexpected probe for {rule}: {run_id}")
        by_rule[rule] = {(h["layer"], h["head"]): h for h in probe["heads"]}
        if len(probe["heads"]) != 12 or set(by_rule[rule]) != set(np.ndindex(3, 4)):
            raise ValueError(f"Expected three layers and four heads for {run_id}")
    if set(by_rule) != set(COLORS):
        raise ValueError("Expected one selected polynomial model for each rule")
    return by_rule


def plot(by_rule, output):
    reference = initial_coefficients(4, "taylor")
    figure, axes = plt.subplots(3, 4, figsize=(10.2, 6.6), sharey=True)
    for (layer, head), axis in np.ndenumerate(axes):
        for rule, color in COLORS.items():
            row = by_rule[rule][layer, head]
            low, high = row["value"]["score_p05"], row["value"]["score_p95"]
            scores = np.linspace(low, high, 256)
            for coefficients, style in ((reference, "--"), (row["polynomial_coefficients_ascending"], "-")):
                weights = np.polynomial.polynomial.polyval(scores, coefficients)
                peak = weights.max()
                axis.plot(scores, weights / peak if peak > 0 else weights, style, color=color,
                          lw=1.8 if style == "-" else 1.1, alpha=1 if style == "-" else .65,
                          marker="." if low == high else None)
        axis.set_ylim(-.04, 1.06)
        axis.set_yticks([0, .5, 1])
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
        axis.tick_params(labelsize=8)
        axis.grid(axis="y", color="#e1e5e6", linewidth=.7)
        axis.spines[["top", "right"]].set_visible(False)
        if layer == 0:
            axis.set_title(f"Head {head}", fontsize=10)
        if head == 0:
            axis.set_ylabel(f"Layer {layer}", fontsize=10)
    legend = [Line2D([], [], color=color, lw=2.2, label=rule.title()) for rule, color in COLORS.items()]
    legend += [Line2D([], [], color="#414448", ls=style, label=label)
               for style, label in (("-", "Learned"), ("--", "Taylor initialization"))]
    figure.suptitle("Polynomial kernel shapes on held-out AB queries", y=.985, fontsize=15)
    figure.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .935), ncols=4, frameon=False,
                  fontsize=10)
    figure.text(.5, .063, "Scaled QK score against a stored value", ha="center", fontsize=11)
    figure.text(.53, .018, "Each curve spans its model’s 5th–95th percentile of scores and is divided by its maximum on that interval.",
                ha="center", fontsize=9)
    figure.text(.012, .51, "Relative kernel weight", ha="left", rotation=90, va="center", fontsize=11)
    figure.subplots_adjust(left=.09, right=.99, bottom=.145, top=.82, hspace=.38, wspace=.22)
    figure.savefig(output, dpi=180, metadata={"Software": "Matplotlib"})
    plt.close(figure)


if __name__ == "__main__":
    plot(selected_heads(), DIRECTORY / "kernel_shapes.png")
