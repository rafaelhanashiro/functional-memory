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
    baseline, failures = None, []
    grouped = defaultdict(lambda: defaultdict(dict))
    for e in entries:
        rid = e["run_id"]
        run = ROOT / "experiments" / e["study"] / "runs" / rid
        rec = json.loads((run / "record.json").read_text())
        if rec["status"] not in ("complete", "numerical_failure"):
            raise ValueError(f"{rid} is {rec['status']}. Report this coordinate before aggregating.")
        if e["role"] == "baseline":
            if baseline is not None:
                raise ValueError("Duplicate baseline")
            baseline = json.loads((run / "completion.json").read_text())["baselines"]
            continue
        recipe = yaml.safe_load((run / "config.yaml").read_text())
        e.setdefault("customer_offset", 0)
        if recipe["model"]["initialization"] != "transformer_reference":
            raise ValueError(f"{rid} is outside the comparison")
        key = tuple(e[k] for k in GROUP + MODEL)
        cell = grouped[key][e["peak_rate"]]
        if e["seed"] in cell:
            raise ValueError(f"Duplicate seed for {rid}")
        if rec["status"] == "numerical_failure":
            failure_file, = run.glob("numerical_failure_step_*.json")
            failure = json.loads(failure_file.read_text())
            failures.append(dict(run_id=rid, label=e["label"], step=failure["step"], reason=failure["reason"]))
            cell[e["seed"]] = dict(run_id=rid, failed=True)
            continue
        c = json.loads((run / "completion.json").read_text())
        c.setdefault("customer_offset", 0)
        if bool(c.get("constant_feature")) != bool(e.get("constant_feature")):
            raise ValueError(f"Incorrect input parameterization for {rid}")
        if any(c[key] != e[key] for key in (*GROUP[1:], *MODEL, "peak_rate", "seed", "horizon", "scale")):
            raise ValueError(f"Selection disagrees with {rid}")
        rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        best = min(rows, key=lambda row: row["val_mse"])
        if (best["step"] != c["best_step"] or best["val_mse"] != c["best_val_mse"]
                or rows[-1]["step"] != c["budget"] or rows[-1]["val_mse"] != c["val_mse"]):
            raise ValueError(f"Invalid checkpoint selection for {rid}")
        cell[e["seed"]] = dict(c, run_id=rid, curve=rows)
    if baseline is None:
        raise ValueError("Missing baseline")
    save_csv("failures", failures)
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
        if any(row.get("failed") for cell in rates.values() for row in cell.values()):
            # Preserve every ID. Do not tune a model on a reduced set of seeds or rates.
            for rate, cell in rates.items():
                validation.append(dict(label, seeds=len(seeds), peak_rate=rate, chosen=False,
                                       failed=sum(bool(r.get("failed")) for r in cell.values()),
                                       ids=" ".join(cell[s]["run_id"] for s in seeds)))
            continue
        best = min(rates, key=lambda rate: (avg(rates[rate].values(), "best_val_mse"), rate))
        for rate, cell in rates.items():
            runs = [cell[seed] for seed in seeds]
            entry = dict(label, parameters=runs[0]["parameter_count"], seeds=len(runs), peak_rate=rate)
            validation.append(dict(entry, chosen=rate == best, failed=0, best_val_mse=avg(runs, "best_val_mse"),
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
        if group[0] == "constant":
            ref = selected.get(("constant", *PRIMARY[1:], mechanism, degree, objective))
            if ref is not None and group[2] != 128:
                rows.append(dict(**dict(zip(GROUP + MODEL, key, strict=True)),
                                 control="constant_128", control_degree=degree,
                                 control_objective=objective, **paired(runs, ref)))
        if group[0] == "longer":
            ref = selected[("constant", *group[1:6], 10000, 0, mechanism, degree, objective)]
            rows.append(dict(**dict(zip(GROUP + MODEL, key, strict=True)),
                             control="10000_steps", control_degree=degree,
                             control_objective=objective, **paired(runs, ref)))
    save_csv("paired", rows)
    return rows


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


def customer_sensitivity(selected):
    """Compare paired seeds within each block and then weight blocks equally."""
    panels = ["unseen_336", "unseen_96"]
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.6))
    fig.subplots_adjust(top=.74, wspace=.35, left=.14)
    fig.suptitle("Effect of training on every patch across customer groups",
                 x=.055, ha="left", fontsize=15, fontweight="bold")
    for ax, panel in zip(axes, panels, strict=True):
        ax.axvline(0, ls="--", color="#687b8a", lw=1.2)
        ax.grid(axis="x", color="#e3e8ee")
        ax.set_axisbelow(True)
        ax.set_title("14 days of history" if panel == PANEL else "4 days of history", loc="left")
        ax.set_xlabel("Change in MSE (%)    ← lower is better")
        ax.set_yticks([0, 1], ["8 customers", "32 customers"])
        ax.set_ylim(1.5, -.5)
        for pos, count in enumerate([8, 32]):
            for m, delta in [("softmax", -.14), ("query", .14)]:
                def score(offset, objective):
                    key = ("customers", 4, 128, count, 336, 8, 10000, offset,
                           m, 4 if m == "query" else None, objective)
                    return avg([r["scores"][panel] for r in selected[key]], "mse")
                offsets = range(0, 224, 32)
                a, b = (np.array([score(o, obj) for o in offsets]) for obj in ("all", "last"))
                change = 100 * (a / b - 1)
                aggregate = 100 * (a.mean() / b.mean() - 1)
                rows.append(dict(customers=count, mechanism=m, panel=panel, final_mse=b.mean(),
                                 every_mse=a.mean(), change_pct=aggregate, better_blocks=int((a < b).sum()),
                                 **{f"offset_{o}_pct": v for o, v in zip(offsets, change, strict=True)}))
                y = pos + delta
                ax.plot([change.min(), change.max()], [y, y], color=COLORS[m], alpha=.45, lw=1)
                ax.scatter(change, np.full_like(change, y), facecolors="white", edgecolors=COLORS[m], s=32)
                ax.plot(aggregate, y, marker="D", color=COLORS[m], ms=7, ls="none",
                        label=NAMES[m] if pos == 0 else None)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="lower center",
               frameon=False, bbox_to_anchor=(.5, -.18))
    save_csv("customer_groups", rows)
    save_plot(fig, "customer_groups")


def scale_comparison(selected, baselines):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 3.7), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(top=.73, wspace=.31)
    fig.suptitle("Four-day forecasts with a constant input coordinate",
                 x=.074, ha="left", fontsize=16, fontweight="bold")
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3e8ee")
        ax.axhline(baselines["ridge"][PANEL]["mse"], ls=":", lw=1.6, color="#394957")
    a.set_ylabel("Standardized MSE   ↓")
    b.set_ylabel("Standardized MSE   ↓")
    a.set_title("Every-patch training at three sizes", loc="left")
    b.set_title("Seven fresh seeds at 23M", loc="left")
    for i, m in enumerate(METHODS):
        def values(role, layers, width):
            key = (role, layers, width, 241, 336, 8, 10000, 0, m, 4 if m in ("static", "query") else None, "all")
            return np.array([r["test_mse"] for r in selected[key]])
        y = [values("constant", l, w).mean() for l, w in [(4, 128), (8, 256), (12, 384)]]
        a.plot([0, 1, 2], y, marker="o", color=COLORS[m], label=NAMES[m], ms=6, lw=1.8)
        seeds = values("confirmation", 12, 384)
        b.scatter(i+np.linspace(-.18, .18, len(seeds)), seeds, s=28, facecolors="white",
                  edgecolors=COLORS[m], zorder=3)
        b.plot(i, seeds.mean(), marker="D", color=COLORS[m], ms=8, zorder=4)
    a.set_xlim(-.12, 2.12)
    a.set_xticks([0, 1, 2], ["0.87M", "6.9M", "23M"])
    b.set_xticks(range(4), ["Softmax", "Exp.", "Static", "Query"])
    b.set_xlim(-.5, 3.5)
    a.set_xlabel("Approximate parameters")
    handles, labels = a.get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles.append(Line2D([], [], color="#394957", ls=":", lw=1.6))
    fig.legend(handles, [*labels, "Ridge"], ncol=5, loc="lower center",
               frameon=False, bbox_to_anchor=(.5, -.15))
    save_plot(fig, "scaling")


def degree_comparison(rows):
    """Contrast degree eight against four at matched sizes and objectives."""
    pairs = {(r["role"], r["layers"], r["objective"], r["mechanism"]): r
             for r in rows if r["role"] in ("constant", "confirmation")
             and r["degree"] == 8 and r["control_degree"] == 4
             and r["mechanism"] == r["control"] and r["objective"] == r["control_objective"]}
    cases = [("constant", 8, "last", "6.9M   ·   Final patch"),
             ("constant", 8, "all", "6.9M   ·   Every patch"),
             ("constant", 12, "last", "23M   ·   Final patch"),
             ("constant", 12, "all", "23M   ·   Every patch"),
             ("confirmation", 12, "all", "23M   ·   Every patch, 7 seeds")]
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 3.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=.26, top=.77, bottom=.19, wspace=.12)
    fig.suptitle("Change in forecast error from degree four to degree eight",
                 x=.05, ha="left", fontsize=16, fontweight="bold")
    for ax, method in zip(axes, ("static", "query"), strict=True):
        ax.set_title(NAMES[method], loc="left", color=COLORS[method])
        ax.axvline(0, color="#526370", lw=1, zorder=1)
        ax.axhspan(3.5, 4.5, color="#eef3f7", zorder=0)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e3e8ee")
        ax.set_yticks(range(len(cases)), [c[-1] for c in cases])
        ax.tick_params(axis="y", length=0, pad=10)
        ax.spines["left"].set_visible(False)
        ax.set_ylim(len(cases) - .5, -.5)
        for i, (role, layers, objective, _) in enumerate(cases):
            row = pairs.get((role, layers, objective, method))
            if row is None:
                ax.text(.03, i, "Incomplete", transform=ax.get_yaxis_transform(), va="center")
                continue
            ax.hlines(i, row["lo"], row["hi"], color=COLORS[method], lw=2.2)
            ax.plot(row["change_pct"], i, "o", ms=8, mec="white", color=COLORS[method])
    fig.text(.61, .04, "Change in unseen-customer MSE (%)    ·    Negative favors degree eight",
             ha="center", fontsize=10)
    save_plot(fig, "degree")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "axes.edgecolor": "#b7c3cc", "axes.titleweight": "bold",
                         "axes.labelcolor": "#293c50", "text.color": "#172e45",
                         "xtick.color": "#394957", "ytick.color": "#394957", "pdf.fonttype": 42})
    groups, baselines = read_selection()
    selected = select(groups, baselines)
    pairs = comparisons(selected, baselines)
    models = primary(selected)
    plot_primary(models, baselines)
    plot_learning(models)
    customer_sensitivity(selected)
    scale_comparison(selected, baselines)
    degree_comparison(pairs)


if __name__ == "__main__":
    main()
