"""Show local attention and next-token prediction changes across an unclipped static update."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from scaffolds.records.selections import verify_pinned_runs


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
COLORS = ("#005a87", "#ae4a0c", "#26734f")
MARKERS = ("o", "s", "D")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(run, sign_run):
    settings = yaml.safe_load((run / "config.yaml").read_text())["evaluation"]
    source = sign_run / settings["sign_file"]
    if sign_run.name != settings["sign_run_id"] or sha256(source) != settings["sign_archive_sha256"]:
        raise ValueError("First-token archive differs from the prediction recipe")
    with np.load(source) as data:
        flips = data["weight_before"] * data["weight_after"] < 0
        head_angles = np.rad2deg(np.arccos(np.clip(data["normalized_cosine"], -1, 1)))
        before = data["y_before"].astype(np.float64)
        after = data["y_after"].astype(np.float64)
        token_ids = data["first_token_id"]
        min_rms = np.minimum(data["rms_before"], data["rms_after"])
    # Concatenate heads exactly as at the input to the attention output projection.
    axes = (2, 3)
    dot = np.sum(before * after, axis=axes)
    norm = np.sqrt(np.sum(before ** 2, axis=axes) * np.sum(after ** 2, axis=axes))
    angles = np.rad2deg(np.arccos(np.clip(dot / norm, -1, 1)))
    changed = flips.any(axis=2)
    affected = changed.any(axis=0)
    squared_changes = np.sum((after - before) ** 2, axis=-1)
    result = {
        "source_sha256": settings["sign_archive_sha256"], "update": settings["ordinary"]["update"],
        "gradient_norm": settings["ordinary"]["gradient_norm_pre_clip"],
        "control_sequences": int((~affected).sum()),
        "control_angle_quantiles_deg": np.quantile(angles[:, ~affected], [.05, .5, .95], axis=1).tolist(),
        "nonflip_head_median_deg": float(np.median(head_angles[~flips])),
        "share_squared_head_change_at_flips": float(squared_changes[flips].sum() / squared_changes.sum()),
        "max_unflipped_layer_sequence_angle_deg": float(angles[~changed].max()),
        "sequences": [],
    }
    threshold = settings["epsilon"] ** .5 * settings["saturation_floor_multiple"]
    for seq in np.flatnonzero(affected):
        observations = [
            dict(layer=int(layer), head=int(head), head_angle_deg=float(head_angles[layer, seq, head]),
                 saturated=bool(min_rms[layer, seq, head] >= threshold))
            for layer, head in zip(*np.where(flips[:, seq, :]), strict=True)
        ]
        result["sequences"].append(dict(sequence=int(seq), token_id=int(token_ids[seq]),
                                       angle_deg=angles[:, seq].tolist(), flips=observations))
    (run / "quiet_head_rotations.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def render(destination):
    selection = yaml.safe_load((HERE / "selection.yaml").read_text())
    (entry,) = [r for r in selection["runs"] if r["role"] == "static_quiet_predictions"]
    verify_pinned_runs(ROOT, [entry])
    run = (ROOT / entry["sources"]["config.yaml"]["path"]).parent
    completion = json.loads((run / "completion.json").read_text())
    for name in ("predictions.csv", "quiet_head_rotations.json"):
        if sha256(run / name) != completion["file_sha256"][name]:
            raise ValueError(f"Measurement changed: {name}")
    movement = json.loads((run / "quiet_head_rotations.json").read_text())
    with (run / "predictions.csv").open() as stream:
        predictions = list(csv.DictReader(stream))
    paired = {int(r["sequence"]): r for r in predictions}
    seqs = movement["sequences"]
    affected = {s["sequence"] for s in seqs}
    other = [r for r in predictions if int(r["sequence"]) not in affected]
    controls = np.array([float(r["kl_pre_post"]) for r in other])
    new_flips = np.array([int(r["replay_flips"]) > 0 for r in other])
    if len(controls) != movement["control_sequences"] or len(paired) != len(predictions):
        raise ValueError("Prediction and attention observations do not align")
    for s in seqs:
        obs = paired[s["sequence"]]
        if int(obs["first_token_id"]) != s["token_id"] or int(obs["archived_flips"]) != len(s["flips"]):
            raise ValueError("First-token identity or sign flips disagree across measurements")
    fig, (layers, output) = plt.subplots(1, 2, figsize=(11, 4.75), gridspec_kw={"width_ratios": [1.42, 1]})
    fig.subplots_adjust(left=.078, right=.97, bottom=.24, top=.76, wspace=.37)
    fig.text(.078, .93, "Sign flips on an ordinary static update", fontsize=18, weight="bold", color="#142534")
    fig.text(.078, .855, f"Update {movement['update']:,}   ·   Global gradient norm {movement['gradient_norm']:.3f}"
             f"   ·   Clipping threshold 1   ·   {len(paired)} first tokens", fontsize=10.5, color="#425667")
    for ax in (layers, output):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#b5c0c7")
        ax.tick_params(labelsize=9, length=3, color="#8a979e")
        ax.set_axisbelow(True)
    low, center, high = np.array(movement["control_angle_quantiles_deg"])
    x = np.arange(len(center))
    layers.fill_between(x, low, high, color="#d9e0e5", alpha=.9)
    layers.plot(x, center, lw=1.2, ls="--", color="#647582")
    layers.set_title("Change in the attention output", loc="left", fontsize=12, weight="bold", pad=10)
    layers.set_yscale("log")
    layers.grid(axis="y", color="#e3e8eb", lw=.7)
    layers.set_yticks([.1, .2, .5, 1, 2, 5, 10, 20, 50],
                      ["0.1°", "0.2°", "0.5°", "1°", "2°", "5°", "10°", "20°", "50°"])
    layers.set_xlim(-.28, x[-1] + .28)
    layers.set_xlabel("Layer (zero-indexed)", fontsize=10)
    layers.set_ylabel("Angle across the update", fontsize=10)
    layers.set_xticks(x[::2])
    for s, color, mark in zip(seqs, COLORS, MARKERS, strict=True):
        curve = np.asarray(s["angle_deg"])
        layers.plot(x, curve, lw=1.65, color=color)
        indices = [f["layer"] for f in s["flips"]]
        layers.scatter(indices, curve[indices], s=35, color=color, marker=mark, edgecolor="white", linewidth=.65, zorder=5)
    layers.legend(handles=[
        Line2D([], [], color="#bdc9d0", lw=6, label="Other sequences, 5th–95th percentile"),
        Line2D([], [], color="#364650", marker="o", ls="", markersize=5, label="Head sign flip")
    ], loc="upper left", fontsize=8, frameon=False)
    output.set_title("Change in next-token predictions", loc="left", fontsize=12, weight="bold", pad=10)
    output.set_xscale("log")
    output.grid(axis="x", color="#e3e8eb", lw=.7)
    # Identical input IDs may repeat in a batch. Retain each occurrence in both panels.
    y = np.random.default_rng(0).uniform(-.17, .17, len(controls))
    if min(controls) <= 0:
        raise ValueError("Log axis requires strictly positive observed KL values")
    output.scatter(controls[~new_flips], y[~new_flips], s=12, alpha=.45, color="#677c8c", linewidths=0)
    output.scatter(controls[new_flips], y[new_flips], s=25, facecolors="white", edgecolors="#263e50",
                   marker="D", linewidths=1)
    for height, (s, color, mark) in enumerate(zip(seqs, COLORS, MARKERS, strict=True), start=1):
        kl = float(paired[s["sequence"]]["kl_pre_post"])
        output.scatter(kl, height, s=58, color=color, marker=mark, edgecolor="white", linewidth=.8, zorder=3)
    output.set_yticks(range(1 + len(seqs)), [f"Other {len(controls)}"] + [f"Sequence {s['sequence']}" for s in seqs])
    for tick, color in zip(output.get_yticklabels()[1:], COLORS, strict=True):
        tick.set_color(color)
    output.set_ylim(-.6, len(seqs) + .6)
    output.set_xlabel("KL(before ‖ after), nats", fontsize=10)
    fig.text(.078, .079, "Angles use the concatenated heads before the output projection. "
             "Each prediction is for the token immediately following the first input.", fontsize=9, color="#425667")
    fig.text(.078, .035, "Open diamonds mark additional sequences that showed a sign flip when the replay also recorded logits.",
             fontsize=9, color="#425667")
    fig.savefig(destination, dpi=170, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize", nargs=2, type=Path, metavar=("PREDICTION_RUN", "ARCHIVED_SIGN_RUN"))
    args = parser.parse_args()
    if args.summarize:
        summarize(*args.summarize)
    else:
        render(HERE / "static_quiet_update.png")
