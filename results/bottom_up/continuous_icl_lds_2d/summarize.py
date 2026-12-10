"""Build summary table and 3x3 (d x H) learning-curve figures for the 4x-data continuous LDS and ICL sweep."""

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

TASKS = ("lds", "switching_lds", "icl_linear", "icl_quadratic", "icl_rbf", "icl_mixed")
MECHANISMS = ("static", "query", "exp", "softmax")
WIDTHS = (64, 128, 256)
HEADS = (1, 2, 4)

STYLE = {
    "static":  {"label": "Static poly (m=4)", "color": "#a04b21", "ls": "-",  "marker": "o"},
    "query":   {"label": "Query poly (m=4)",  "color": "#7c3aed", "ls": "-",  "marker": "s"},
    "exp":     {"label": "Exp (unnorm)",      "color": "#146d8a", "ls": "-",  "marker": "^"},
    "softmax": {"label": "Softmax",           "color": "#52525b", "ls": "--", "marker": "D"},
}

PLOT_CFG = {
    "lds":           {"yscale": "log",    "floor": 0.044391, "floor_label": "Bayes floor (0.0444)"},
    "switching_lds": {"yscale": "linear", "floor": None,     "floor_label": None},
    "icl_linear":    {"yscale": "log",    "floor": 0.0025,   "floor_label": "Noise floor (0.0025)"},
    "icl_quadratic": {"yscale": "linear", "floor": None,     "floor_label": None},
    "icl_rbf":       {"yscale": "linear", "floor": None,     "floor_label": None},
    "icl_mixed":     {"yscale": "linear", "floor": None,     "floor_label": None},
}


def summarize() -> None:
    selection = yaml.safe_load((HERE / "selection.yaml").read_text())
    entries = selection["runs"]
    study = Path(selection["study"]).name
    verify_pinned_runs(ROOT, [dict(e, study=study) for e in entries])

    rows = []
    curves: dict[tuple[str, int, int, str], list[tuple[np.ndarray, np.ndarray]]] = {}

    for entry in entries:
        run = ROOT / selection["study"] / "runs" / entry["run_id"]
        record = json.loads((run / "record.json").read_text())
        if record["status"] != "complete":
            raise ValueError(f"Expected completed run, got {record['status']!r} for {entry['run_id']}")
        best = json.loads((run / "best_validation.json").read_text())
        comp = json.loads((run / "completion.json").read_text())
        metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]

        # Skip step 0 (init ~1.0) so curves show training dynamics clearly across steps 3k..60k.
        steps = np.array([m["step"] for m in metrics if m["step"] > 0], dtype=np.float64) / 1000.0
        vals = np.array([m["val_mse_late"] for m in metrics if m["step"] > 0], dtype=np.float64)
        key = (entry["task"], int(entry["hidden_size"]), int(entry["num_heads"]), entry["mechanism"])
        curves.setdefault(key, []).append((steps, vals))

        row = {
            "task": entry["task"],
            "mechanism": entry["mechanism"],
            "hidden_size": int(entry["hidden_size"]),
            "num_heads": int(entry["num_heads"]),
            "qk_head_dim": int(entry["qk_head_dim"]),
            "seed": int(entry["seed"]),
            "run_id": entry["run_id"],
            "best_step": int(best["step"]),
            "best_val_mse_late": float(best["val_mse_late"]),
            "terminal_val_mse_late": float(comp["val_mse_late"]),
            "ood_length_mse_late": float(best["ood_length_mse_late"]),
            "ood_scale_norm_mse_late": float(best["ood_scale_norm_mse_late"]),
            "val_mse_late_linear": best.get("val_mse_late_linear", ""),
            "val_mse_late_quadratic": best.get("val_mse_late_quadratic", ""),
            "val_mse_late_rbf": best.get("val_mse_late_rbf", ""),
        }
        rows.append(row)

    with (HERE / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    for task in TASKS:
        cfg = PLOT_CFG[task]
        fig, axes = plt.subplots(3, 3, figsize=(10.8, 7.6), sharex=True, sharey=True, layout="constrained")
        handles, labels = [], []
        for r_idx, d in enumerate(WIDTHS):
            for c_idx, H in enumerate(HEADS):
                axis = axes[r_idx, c_idx]
                dk = d // H
                for mech in MECHANISMS:
                    st = STYLE[mech]
                    series = curves[(task, d, H, mech)]
                    xs = series[0][0]
                    ys_all = np.stack([y for _, y in series], axis=0)
                    for y in ys_all:
                        axis.plot(xs, y, color=st["color"], ls=st["ls"], lw=0.8, alpha=0.22)
                    line, = axis.plot(
                        xs, ys_all.mean(axis=0),
                        color=st["color"], ls=st["ls"], lw=1.7, marker=st["marker"], ms=3.0, markevery=2,
                        label=st["label"],
                    )
                    if r_idx == 0 and c_idx == 0:
                        handles.append(line)
                        labels.append(st["label"])
                if cfg["floor"] is not None:
                    fline = axis.axhline(cfg["floor"], color="#a1a1aa", ls=":", lw=1.1)
                    if r_idx == 0 and c_idx == 0:
                        handles.append(fline)
                        labels.append(cfg["floor_label"])
                axis.set_title(f"$d = {d},\\; H = {H}\\;(d_K = {dk})$", fontsize=9.8)
                axis.set_xticks([15, 30, 45, 60])
                axis.set_yscale(cfg["yscale"])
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
        fig.savefig(HERE / f"{task}.png", dpi=160, metadata={"Software": "Matplotlib"})
        plt.close(fig)


if __name__ == "__main__":
    summarize()
