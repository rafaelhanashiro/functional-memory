"""Plot the query residual measurements. The optional measure command reads original run files."""
import argparse
import csv
import hashlib
import json
from math import exp
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import yaml

from scaffolds.records.selections import verify_pinned_runs

HERE = Path(__file__).resolve().parent
PPL = "perplexity.csv"
PROBES = "probe_summary.csv"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def summarize(data, form, score):
    """Median fixed-score weight across sampled rows/heads and pooled negative-score shares."""
    coeff = data["coefficients"].astype(np.float64)
    orders = data["orders"]
    residual = (coeff * np.power(float(score), orders)).sum(axis=-1)
    if form == "exp_add":
        weights = exp(score) + residual
    elif form == "exp_product":
        weights = exp(score) * (1 + residual)
    else:
        raise ValueError(f"Unexpected residual form {form}")
    edges = data["bin_edges"]
    if 0 not in edges:
        raise ValueError("Expected a score-bin boundary at zero")
    neg = edges[1:] <= 0

    def share(array):
        return array[..., neg].sum(dtype=np.float64) / array.sum(dtype=np.float64)

    return (np.median(weights), share(data["bias_abs"]), share(data["pair_count"]))


def write_table(path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def measure(selection, roots, output_dir):
    perf, probes = [], []
    for run in selection["runs"]:
        rid = run["run_id"]
        rel = Path("experiments") / run["study"] / "runs" / rid
        root = next((r for r in roots if (r / rel / "completion.json").is_file()), None)
        if root is None:
            raise FileNotFoundError(f"No completed run found for {rid} among the supplied source roots")
        verify_pinned_runs(root, [run])
        folder = root / rel
        best = json.loads((folder / "best_validation.json").read_text())
        end = json.loads((folder / "completion.json").read_text())
        perf.append((run["form"], run["constant"], rid, best["step"], best["validation_perplexity"],
                     end["final_step"], end["validation_perplexity"]))
        if "probes" not in run:
            continue
        for update in selection["settings"]["probe_updates"]:
            archive = folder / f"query_dynamics_queries_{update:06d}.npz"
            if digest(archive) != run["probes"][update]:
                raise ValueError(f"Probe digest mismatch for {archive}")
            with np.load(archive, allow_pickle=False) as data:
                if (int(data["update"]), int(data["pre_update_step"])) != (update, update - 1):
                    raise ValueError(f"Probe/update mismatch for {archive}")
                values = summarize(data, run["form"], selection["settings"]["score"])
            if not np.isfinite(values).all():
                raise ValueError(f"Invalid measurements in {archive}")
            probes.append((rid, run["form"], update, *(format(v, ".12g") for v in values)))
    output_dir.mkdir(parents=True, exist_ok=True)
    write_table(output_dir / PPL, ("form", "constant", "run_id", "best_step", "best_ppl",
                                  "terminal_step", "terminal_ppl"), perf)
    write_table(output_dir / PROBES, ("run_id", "form", "update", "median_weight",
                                     "negative_bias_gradient_share", "negative_pair_share"), probes)


def render(selection, output, table_dir=HERE):
    for name, checksum in selection["derived_tables"].items():
        if digest(table_dir / name) != checksum:
            raise ValueError(f"Unexpected contents of {name}")
    with (table_dir / PROBES).open() as handle:
        rows = list(csv.DictReader(handle))
    steps = selection["settings"]["probe_updates"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
    fig.subplots_adjust(left=.08, right=.97, bottom=.2, top=.76, wspace=.30)
    handles = []
    for form, label, color, line, marker in [
        ("exp_add", r"$e^s + R(s)$", "#9a402b", "-", "o"),
        ("exp_product", r"$e^s(1 + R(s))$", "#17658b", "--", "s"),
    ]:
        selected = [r for r in rows if r["form"] == form]
        updates = [int(r["update"]) for r in selected]
        if updates != steps:
            raise ValueError(f"Unexpected probe schedule for {form}")
        for ax, column, factor in zip(axes, ("median_weight", "negative_bias_gradient_share"), (1, 100)):
            y = [float(r[column]) * factor for r in selected]
            h, = ax.plot(updates, y, label=label, color=color, ls=line, marker=marker,
                         linewidth=1.8, markersize=3.8)
            ax.annotate(f"{y[-1]:.3f}" if factor == 1 else
                        (f"{y[-1]:.1f}%" if y[-1] >= 1 else f"{y[-1]:.2f}%"),
                        (steps[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=9, color=color, fontweight="bold",
                        annotation_clip=False)
        handles.append(h)
    axes[0].set_title(f"Median weight at score {selection['settings']['score']}", loc="left", fontsize=12)
    axes[1].set_title("Bias-gradient share from negative scores", loc="left", fontsize=12)
    axes[0].axhline(0, color="0.7", linewidth=.7, zorder=0)
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}%"))
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlim(.85, 35000)
        ax.set_xticks([1, 10, 100, 1000, 7500], ["1", "10", "100", "1k", "7.5k"])
        ax.minorticks_off()
        ax.set_xlabel("Training update (log scale)")
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .985),
               ncol=2, frameon=False, fontsize=11)
    fig.savefig(output, dpi=160, metadata={"Software": "Matplotlib"}, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="command")
    m = cmds.add_parser("measure", help="Rebuild the two summaries from original run folders")
    m.add_argument("--source-root", type=Path, required=True, action="append",
                   help="Repository root containing original run files, repeatable")
    m.add_argument("--output-dir", type=Path, default=HERE)
    f = cmds.add_parser("plot", help="Render from the committed summaries")
    f.add_argument("--output", type=Path, default=HERE / "residual_dynamics.png")
    args = p.parse_args()
    selection = yaml.safe_load((HERE / "selection.yaml").read_text())
    if args.command == "measure":
        measure(selection, args.source_root, args.output_dir)
    else:
        render(selection, getattr(args, "output", HERE / "residual_dynamics.png"))


if __name__ == "__main__":
    main()
