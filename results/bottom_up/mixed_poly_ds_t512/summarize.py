"""Build summary table, 3x3 (d x H) T=512 learning curves, and horizon-scaling plot for mixed-degree Chebyshev DS."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from scaffolds.records.selections import verify_pinned_runs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

MECHANISMS = ("static", "query", "exp", "softmax")
WIDTHS = (64, 128, 256)
HEADS = (1, 2, 4)
HORIZONS = (64, 256, 512)

STYLE = {
    "static":  {"label": "Static poly (m=4)", "color": "#a04b21", "ls": "-",  "marker": "o"},
    "query":   {"label": "Query poly (m=4)",  "color": "#7c3aed", "ls": "-",  "marker": "s"},
    "exp":     {"label": "Exp (unnorm)",      "color": "#146d8a", "ls": "-",  "marker": "^"},
    "softmax": {"label": "Softmax",           "color": "#52525b", "ls": "--", "marker": "D"},
}


def summarize() -> None:
    selection = yaml.safe_load((HERE / "selection.yaml").read_text())
    entries = selection["runs"]
    study = Path(selection["study"]).name
    verify_pinned_runs(ROOT, [dict(e, study=study) for e in entries])

    rows = []
    curves_512: dict[tuple[int, int, str], list[tuple[np.ndarray, np.ndarray]]] = {}
    excess_by_horizon: dict[tuple[int, int, int, str], list[float]] = {}

    for entry in entries:
        run = ROOT / selection["study"] / "runs" / entry["run_id"]
        record = json.loads((run / "record.json").read_text())
        if record["status"] != "complete":
            raise ValueError(f"Expected completed run, got {record['status']!r} for {entry['run_id']}")
        best = json.loads((run / "best_validation.json").read_text())
        comp = json.loads((run / "completion.json").read_text())
        ev = json.loads((run / "oracle_eval.json").read_text())
        metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]

        seq_len = int(entry["sequence_length"])
        d = int(entry["hidden_size"])
        h = int(entry["num_heads"])
        mech = entry["mechanism"]

        if seq_len == 512:
            steps = np.array([m["step"] for m in metrics if m["step"] > 0], dtype=np.float64) / 1000.0
            vals = np.array([m["val_mse_late"] for m in metrics if m["step"] > 0], dtype=np.float64)
            curves_512.setdefault((d, h, mech), []).append((steps, vals))

        excess_by_horizon.setdefault((seq_len, d, h, mech), []).append(float(ev["excess_mse_late"]))

        rows.append({
            "sequence_length": seq_len,
            "hidden_size": d,
            "num_heads": h,
            "qk_head_dim": int(entry["qk_head_dim"]),
            "mechanism": mech,
            "seed": int(entry["seed"]),
            "run_id": entry["run_id"],
            "best_step": int(best["step"]),
            "best_val_mse_late": float(best["val_mse_late"]),
            "terminal_val_mse_late": float(comp["val_mse_late"]),
            "best_val_mse_late_deg1": float(best["val_mse_late_deg1"]),
            "best_val_mse_late_deg2": float(best["val_mse_late_deg2"]),
            "best_val_mse_late_deg3": float(best["val_mse_late_deg3"]),
            "excess_mse_late": float(ev["excess_mse_late"]),
            "excess_mse_late_deg1": float(ev["excess_mse_late_deg1"]),
            "excess_mse_late_deg2": float(ev["excess_mse_late_deg2"]),
            "excess_mse_late_deg3": float(ev["excess_mse_late_deg3"]),
            "oracle_mse_late": float(ev["oracle_mse_late"]),
        })

    with (HERE / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    # 1) 3x3 (d x H) learning curves at T = 512
    noise_floor_512 = 0.044391
    fig, axes = plt.subplots(3, 3, figsize=(10.8, 7.6), sharex=True, sharey=True, layout="constrained")
    handles, labels = [], []
    for r_idx, d in enumerate(WIDTHS):
        for c_idx, h in enumerate(HEADS):
            axis = axes[r_idx, c_idx]
            dk = d // h
            for mech in MECHANISMS:
                st = STYLE[mech]
                series = curves_512[(d, h, mech)]
                xs = series[0][0]
                ys_all = np.stack([y for _, y in series], axis=0)
                for y in ys_all:
                    axis.plot(xs, y, color=st["color"], ls=st["ls"], lw=0.8, alpha=0.25)
                line, = axis.plot(
                    xs, ys_all.mean(axis=0),
                    color=st["color"], ls=st["ls"], lw=1.7, marker=st["marker"], ms=3.5,
                    label=st["label"],
                )
                if r_idx == 0 and c_idx == 0:
                    handles.append(line)
                    labels.append(st["label"])
            fline = axis.axhline(noise_floor_512, color="#a1a1aa", ls=":", lw=1.1)
            if r_idx == 0 and c_idx == 0:
                handles.append(fline)
                labels.append(f"Noise floor ({noise_floor_512:.4f})")
            axis.set_title(f"$d = {d},\\; H = {h}\\;(d_K = {dk})$", fontsize=9.8)
            axis.set_xticks([5, 10, 15, 20, 25, 30])
            axis.set_yscale("log")
            axis.grid(axis="y", which="major", alpha=0.22)
            axis.spines[["top", "right"]].set_visible(False)
            if r_idx == 2:
                axis.set_xlabel("Training updates (thousands)", fontsize=9.2)
            if c_idx == 0:
                axis.set_ylabel("Held-out late MSE", fontsize=9.2)
    fig.legend(
        handles, labels,
        loc="outside upper center",
        ncol=len(handles),
        frameon=False,
        fontsize=8.8,
        columnspacing=1.4,
        handlelength=2.2,
    )
    fig.savefig(HERE / "mixed_poly_ds_t512.png", dpi=160, metadata={"Software": "Matplotlib"})
    plt.close(fig)

    # 2) Compact 1x2 horizon-scaling log-log plot (Excess MSE vs T in {64, 256, 512})
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), sharex=True, sharey=True, layout="constrained")
    h_handles, h_labels = [], []
    ts = np.array(HORIZONS, dtype=np.float64)
    for ax_idx, (d, h) in enumerate(((64, 1), (256, 4))):
        axis = axes[ax_idx]
        for mech in MECHANISMS:
            st = STYLE[mech]
            means = [float(np.mean(excess_by_horizon[(t, d, h, mech)])) for t in HORIZONS]
            line, = axis.plot(
                ts, means,
                color=st["color"], ls=st["ls"], lw=1.9, marker=st["marker"], ms=4.8,
                label=st["label"],
            )
            if ax_idx == 0:
                h_handles.append(line)
                h_labels.append(st["label"])
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.set_xticks(HORIZONS)
        axis.set_xticklabels([str(t) for t in HORIZONS])
        axis.set_title(f"$d = {d},\\; H = {h}\\;(d_K = {d // h})$", fontsize=10.2)
        axis.set_xlabel("Sequence length $T$", fontsize=9.5)
        axis.grid(axis="y", which="major", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Excess late MSE above $rU_k(W\\hat{x}_t)$", fontsize=9.5)
    fig.legend(
        h_handles, h_labels,
        loc="outside upper center",
        ncol=len(h_handles),
        frameon=False,
        fontsize=8.9,
        columnspacing=1.5,
        handlelength=2.2,
    )
    fig.savefig(HERE / "mixed_poly_ds_horizon_scaling.png", dpi=160, metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    summarize()
