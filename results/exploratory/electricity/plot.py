"""Regenerate the pooled forecasting comparisons from pinned run outputs."""
from collections import defaultdict
import csv
from itertools import product
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import yaml

from scaffolds.records.selections import verify_pinned_runs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PANEL = "unseen_336"
GROUP = ("role", "layers", "width", "customers", "context", "patch", "budget", "customer_offset")
MODEL = ("mechanism", "degree", "objective")
METHODS = ("softmax", "exp", "static", "query")
NAMES = dict(softmax="Softmax", exp="Exponential", static="Static polynomial", query="Query polynomial")
COLORS = dict(softmax="#315993", exp="#b76b16", static="#008673", query="#a04375")
PRIMARY = ("primary", 4, 128, 241, 336, 8, 10000, 0)


def save_csv(name, rows):
    keys = dict.fromkeys(key for row in rows for key in row)
    with (HERE / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def read_selection():
    sel = yaml.safe_load((HERE / "selection.yaml").read_text())
    entries, plan = sel["runs"], sel["primary"]
    verify_pinned_runs(ROOT, entries)
    if len({e["run_id"] for e in entries}) != len(entries):
        raise ValueError("Duplicate run ID")
    expected = set(product(plan["mechanisms"], plan["objective_order"], plan["rates"], plan["seeds"]))
    actual = {(r["mechanism"], r["objective"], r["peak_rate"], r["seed"])
              for r in entries if r["role"] == "primary"}
    if expected != actual or plan["panel"] != PANEL or plan["metric"] != "mse":
        raise ValueError("Unexpected primary comparison")
    baseline = None
    grouped = defaultdict(lambda: defaultdict(dict))
    for e in entries:
        rid = e["run_id"]
        run = ROOT / "experiments" / e["study"] / "runs" / rid
        rec = json.loads((run / "record.json").read_text())
        if rec["status"] != "complete":
            raise ValueError(f"{rid} is {rec['status']}. Report this coordinate before aggregating.")
        c = json.loads((run / "completion.json").read_text())
        if e["role"] == "baseline":
            if baseline is not None:
                raise ValueError("Duplicate baseline")
            baseline = c["baselines"]
            continue
        recipe = yaml.safe_load((run / "config.yaml").read_text())
        e.setdefault("customer_offset", 0)
        c.setdefault("customer_offset", 0)
        if recipe["model"]["initialization"] != "transformer_reference":
            raise ValueError(f"{rid} is outside the comparison")
        if any(c[key] != e[key] for key in (*GROUP[1:], *MODEL, "peak_rate", "seed", "horizon", "scale")):
            raise ValueError(f"Selection disagrees with {rid}")
        rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        best = min(rows, key=lambda row: row["val_mse"])
        if (best["step"] != c["best_step"] or best["val_mse"] != c["best_val_mse"]
                or rows[-1]["step"] != c["budget"] or rows[-1]["val_mse"] != c["val_mse"]):
            raise ValueError(f"Invalid checkpoint selection for {rid}")
        key = tuple(e[k] for k in GROUP + MODEL)
        cell = grouped[key][e["peak_rate"]]
        if e["seed"] in cell:
            raise ValueError(f"Duplicate seed for {rid}")
        cell[e["seed"]] = dict(c, run_id=rid, curve=rows)
    if baseline is None:
        raise ValueError("Missing baseline")
    return grouped, baseline


def avg(runs, field):
    return np.mean([run[field] for run in runs])


def summary(scores):
    values = [score["mse"] for score in scores]
    return dict(mse=np.mean(values), seed_sd=np.std(values, ddof=1) if len(values) > 1 else None,
                mae=avg(scores, "mae"), mase24=avg(scores, "mase24"), windows=scores[0]["windows"])


def select(groups, baselines):
    selected, validation, scores = {}, [], []
    for key, rates in groups.items():
        label = dict(zip(GROUP + MODEL, key, strict=True))
        seeds = sorted(next(iter(rates.values())))
        if any(sorted(cell) != seeds for cell in rates.values()):
            raise ValueError(f"Unmatched seeds at {key}")
        best = min(rates, key=lambda rate: (avg(rates[rate].values(), "best_val_mse"), rate))
        for rate, cell in rates.items():
            runs = [cell[seed] for seed in seeds]
            entry = dict(label, parameters=runs[0]["parameter_count"], seeds=len(runs), peak_rate=rate)
            validation.append(dict(entry, chosen=rate == best, best_val_mse=avg(runs, "best_val_mse"),
                                   terminal_val_mse=avg(runs, "val_mse"),
                                   mean_best_step=avg(runs, "best_step"),
                                   ids=" ".join(run["run_id"] for run in runs)))
            if rate == best:
                selected[key] = runs
                for panel in runs[0]["scores"]:
                    scores.append(dict(entry, panel=panel,
                                       **summary([r["scores"][panel] for r in runs])))
    for method, panels in baselines.items():
        for panel, score in panels.items():
            scores.append(dict(role="baseline", mechanism=method, panel=panel, **summary([score])))
    save_csv("validation", validation)
    save_csv("summary", scores)
    return selected


def paired(a, b):
    """Crossed bootstrap. Keep the same sampled seeds and customers on both sides."""
    def matrix(runs):
        series = [r["scores"][PANEL]["mse_by_customer"] for r in runs]
        return np.array([[d[i] for i in sorted(d)] for d in series])

    if [r["seed"] for r in a] != [r["seed"] for r in b]:
        raise ValueError("Pairing requires the same seeds")
    ids = [set(r["scores"][PANEL]["mse_by_customer"]) for r in a + b]
    if not all(s == ids[0] and len(s) == 40 for s in ids):
        raise ValueError("Pairing requires the 40 held-out customers")
    x, y = matrix(a), matrix(b)
    rng = np.random.default_rng(20261214)
    n, k = x.shape
    seeds = rng.integers(n, size=(10000, n, 1))
    customers = rng.integers(k, size=(10000, 1, k))
    left, right = (values[seeds, customers].mean(axis=(1, 2)) for values in (x, y))
    lo, hi = np.quantile(100 * (left / right - 1), [.025, .975])
    return dict(change_pct=100 * (x.mean() / y.mean() - 1), lo=lo, hi=hi,
                wins_customers=int((x.mean(0) < y.mean(0)).sum()),
                wins_seeds=int((x.mean(1) < y.mean(1)).sum()), seeds=n,
                seed_differences=" ".join(f"{v:.7f}" for v in (x-y).mean(1)))


def comparisons(selected, baselines):
    rows = []
    for key, runs in selected.items():
        *group, mechanism, degree, objective = key
        targets = []
        if objective in ("all", "random"):
            targets.append((mechanism, degree, "last"))
        if objective == "all":
            targets.append((mechanism, degree, "random"))
        if mechanism != "softmax":
            targets.append(("softmax", None, objective))
        if degree:
            targets.append(("exp", None, objective))
            if mechanism == "query":
                targets.append(("static", degree, objective))
            if degree != 4:
                targets.append((mechanism, 4, objective))
        for control in [*targets, ("ridge", None, None)]:
            ref = selected.get((*group, *control))
            if ref is None and group[0] == "degree" and control[1] in (None, 4):
                ref = selected.get((*PRIMARY, *control))
            if control[0] == "ridge":
                ref = [dict(seed=r["seed"], scores=baselines["ridge"]) for r in runs]
            if ref is not None:
                rows.append(dict(**dict(zip(GROUP + MODEL, key, strict=True)),
                                 control=control[0], control_degree=control[1],
                                 control_objective=control[2], **paired(runs, ref)))
        if group[0] in {"customers", "patch", "scale", "duration"} and group[-1] == 0:
            ref = selected[(*PRIMARY, mechanism, degree, objective)]
            rows.append(dict(**dict(zip(GROUP + MODEL, key, strict=True)),
                             control="primary", control_degree=degree,
                             control_objective=objective, **paired(runs, ref)))
    save_csv("paired", rows)


def save_plot(fig, name):
    for ext in ("png", "pdf"):
        metadata = {"Creator": "Electricity forecasting study"}
        if ext == "pdf":
            metadata.update(CreationDate=None, ModDate=None)
        fig.savefig(HERE / f"{name}.{ext}", dpi=175, bbox_inches="tight",
                    pad_inches=.2, facecolor="white", metadata=metadata)
    plt.close(fig)


def primary(selected):
    return {(m, o): selected[(*PRIMARY, m, 4 if m in ("static", "query") else None, o)]
            for m in METHODS for o in ("last", "all")}


def plot_primary(models, baseline):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.85), gridspec_kw=dict(width_ratios=[1, 1.18]))
    fig.subplots_adjust(wspace=.31, top=.76)
    fig.suptitle("Forecasting four days for 40 unseen customers", x=.08, ha="left",
                 fontsize=16, fontweight="bold")
    a, b = axes
    for ax in axes:
        ax.grid(axis="y", color="#e3e8ee", zorder=-1)
        ax.set_axisbelow(True)
        ax.set_ylabel("Standardized MSE   ↓")
    a.set_title("14 days of history", loc="left")
    b.set_title("Less history at evaluation", loc="left")
    for i, method in enumerate(METHODS):
        for obj, offset, marker in [("last", -.14, "o"), ("all", .14, "D")]:
            runs = models[method, obj]
            color = COLORS[method]
            ys = np.array([[r["scores"][f"unseen_{c}"]["mse"] for c in (96, 192, 336)] for r in runs])
            kw = dict(marker=marker, color=color, mfc="white" if obj == "last" else color, mew=1.4, ms=6)
            a.plot(i+offset+np.linspace(-.06, .06, len(ys)), ys[:, 2], ".", color=color, alpha=.5)
            a.plot(i+offset, ys[:, 2].mean(), **kw)
            b.plot([4, 8, 14], ys.mean(0), ls="--" if obj == "last" else "-", lw=1.65, **kw)
    a.set_xticks(range(4), ["Softmax", "Exp.", "Static", "Query"])
    a.set_xlim(-.5, 3.5)
    a.axhline(baseline["ridge"][PANEL]["mse"], ls=":", color="#394957", lw=1.6)
    b.plot([4, 8, 14], [baseline["ridge"][f"unseen_{c}"]["mse"] for c in (96, 192, 336)],
           ls=":", color="#394957", lw=1.6)
    b.set_xticks([4, 8, 14], ["4 days", "8 days", "14 days"])
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="#394957", ls="--", marker="o", mfc="white", label="Final patch"),
               Line2D([], [], color="#394957", marker="D", label="Every patch"),
               Line2D([], [], color="#394957", ls=":", label="Ridge")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.07, .91),
               ncol=3, frameon=False, fontsize=10)
    save_plot(fig, "forecast")


def plot_learning(models):
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.45), sharey=True)
    fig.subplots_adjust(top=.76, wspace=.1)
    fig.suptitle("Validation error during training", x=.08, ha="left", fontsize=16, fontweight="bold")
    for ax, obj in zip(axes, ("last", "all"), strict=True):
        ax.set_title("Final patch" if obj == "last" else "Every patch", loc="left")
        ax.grid(axis="y", color="#e3e8ee")
        ax.set_xlabel("Millions of input patches")
        for m in METHODS:
            runs = models[m, obj]
            steps = np.array([r["step"] for r in runs[0]["curve"]])
            errors = np.array([[r["val_mse"] for r in run["curve"]] for run in runs])
            x = steps * 64 * 42 / 1e6
            ax.plot(x, errors.mean(0), color=COLORS[m], lw=1.8, label=NAMES[m])
            ax.fill_between(x, errors.min(0), errors.max(0), color=COLORS[m], alpha=.08)
    axes[0].set_ylabel("Standardized MSE   ↓")
    fig.legend(*axes[1].get_legend_handles_labels(), ncol=4, loc="lower center",
               frameon=False, bbox_to_anchor=(.5, -.16))
    save_plot(fig, "learning")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "axes.edgecolor": "#b7c3cc", "axes.titleweight": "bold",
                         "axes.labelcolor": "#293c50", "text.color": "#172e45",
                         "xtick.color": "#394957", "ytick.color": "#394957", "pdf.fonttype": 42})
    groups, baselines = read_selection()
    selected = select(groups, baselines)
    comparisons(selected, baselines)
    models = primary(selected)
    plot_primary(models, baselines)
    plot_learning(models)


if __name__ == "__main__":
    main()
