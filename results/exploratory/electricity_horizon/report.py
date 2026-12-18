"""Select an explicit grid, check live outcomes or report paired forecasts from pinned files."""
import argparse
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
import yaml

from scaffolds.records.selections import run_sources, verify_pinned_runs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDY = ROOT / "experiments/electricity"
SELECTION = HERE / "selection.yaml"
SCALED_SELECTION = HERE / "selection_scaled.yaml"
SCALED_SHAPES = [(8, 256), (12, 384)]
SEEDS = [11, 23, 37, 53, 71]
HEADS = [1, 2, 4]
MODES = ["direct", "residual"]
VARIANTS = ["exp_base", "poly_base", "exp_query", "poly_query", "exp_temp", "poly_coeff"]
CELLS = list(product(MODES, HEADS, VARIANTS))
PLAN = dict(panel="unseen_336", metric="mse", checkpoint="minimum val_mse, earliest tie",
            seeds=SEEDS, heads=HEADS, modes=MODES, variants=VARIANTS, primary=["poly_coeff", "exp_temp"],
            resamples=10000, bootstrap_seed=20261214)
SCALED_PLAN = dict(PLAN, shapes=[list(shape) for shape in SCALED_SHAPES], peak_rate=0.0001)


def read(path):
    return json.loads(path.read_text())


def recipe(run, scaled=False):
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    settings = cfg["data"]["dataset_config"]
    model, seed = cfg["model"], cfg["train"]["seed"]
    shape = (model["num_layers"], model["hidden_size"])
    heads = model["num_heads"]
    polynomial = settings["horizon_variant"].startswith("poly_")
    common = dict(customers=241, context=336, patch=8, horizon=96, objective="all",
                  constant_feature=True, selection_context=336, scale="causal_prefix",
                  forecast_days=4, day_embedding_std=0.1, forecast_layer="last")
    if (not common.items() <= settings.items() or model["initialization"] != "transformer_reference"
            or cfg["optim"]["total_steps"] != 10000 or cfg["data"]["shuffle_seed"] != seed
            or (settings["forecast_mode"] == "residual") != ("ridge" in settings)
            or shape not in (SCALED_SHAPES if scaled else [(4, 128)])
            or model["num_kv_heads"] != heads or heads * model["qk_head_dim"] != shape[1]
            or heads * model["value_head_dim"] != shape[1] or model["attention_normalization"]
            or model["attention_degree"] != (4 if polynomial else None)
            or model["attention_coefficient_conditioning"] != ("query" if polynomial else "static")):
        raise ValueError(f"Unexpected comparison settings for {run.name}")
    return dict(study="electricity", run_id=run.name, label=cfg["train"]["wandb_run_name"],
                forecast_mode=settings["forecast_mode"], heads=model["num_heads"],
                variant=settings["horizon_variant"], seed=seed, rate=cfg["optim"]["learning_rate"],
                **(dict(layers=shape[0], width=shape[1]) if scaled else {}))


def cell(entry):
    return entry["forecast_mode"], entry["heads"], entry["variant"]


def check_grid(entries):
    expected = {(*key, s) for key in CELLS for s in SEEDS}
    if (len(entries) != len(expected) or len({e["run_id"] for e in entries}) != len(entries)
            or {(*cell(e), e["seed"]) for e in entries} != expected
            or {e["study"] for e in entries} != {"electricity"} or len({e["rate"] for e in entries}) != 1):
        raise ValueError("Expected the complete matched grid of 180 distinct Electricity runs")


def grids(entries, scaled):
    """Require an exact grid for each requested shape, with no reuse across shapes."""
    if not scaled:
        check_grid(entries)
        return {"": entries}
    if (len({e["run_id"] for e in entries}) != len(entries)
            or {(e["layers"], e["width"]) for e in entries} != set(SCALED_SHAPES)
            or {e["rate"] for e in entries} != {SCALED_PLAN["peak_rate"]}):
        raise ValueError("Expected two disjoint Electricity grids at the fixed peak rate")
    groups = {}
    for depth, width in SCALED_SHAPES:
        group = [e for e in entries if (e["layers"], e["width"]) == (depth, width)]
        check_grid(group)
        groups[f"_l{depth}_d{width}"] = group
    return groups


def select(path, scaled=False):
    ids = [row.split()[0] for row in path.read_text().splitlines() if row.strip()]
    entries = [recipe(STUDY / "runs" / rid, scaled) for rid in ids]
    grids(entries, scaled)
    entries.sort(key=lambda e: (e.get("layers", 4), CELLS.index(cell(e)), e["seed"]))
    for e in entries:
        e["sources"] = run_sources(ROOT, e["study"], e["run_id"])
    selection = SCALED_SELECTION if scaled else SELECTION
    plan = SCALED_PLAN if scaled else PLAN
    with selection.open("x") as f:
        yaml.safe_dump(dict(study="experiments/electricity", analysis=plan, runs=entries), f, sort_keys=False)
    print(f"Pinned {len(entries)} runs in {selection}")


def score(run, entry, customers):
    c = read(run / "completion.json")
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    best = min(rows, key=lambda r: r["val_mse"])
    if ((best["step"], best["val_mse"], rows[-1]["step"], rows[-1]["val_mse"])
            != (c["best_step"], c["best_val_mse"], 10000, c["val_mse"])
            or (c["forecast_mode"], c["horizon_variant"], c["seed"])
            != (entry["forecast_mode"], entry["variant"], entry["seed"])):
        raise ValueError(f"Invalid checkpoint or settings for {run.name}")
    if ((c["layers"], c["width"], c["heads"], c["peak_rate"])
            != (entry.get("layers", 4), entry.get("width", 128), entry["heads"], entry["rate"])):
        raise ValueError(f"Completion disagrees with model shape or rate for {run.name}")
    panel = c["scores"][PLAN["panel"]]
    days = np.array([panel["mse_by_customer_day"][i] for i in customers])
    if (days.shape != (40, 4) or not np.isfinite(days).all() or np.min(days) < 0
            or panel["windows"] != 3600 or set(panel["mse_by_customer_day"]) != set(customers)):
        raise ValueError(f"Unexpected test panel for {run.name}")
    np.testing.assert_allclose(days.mean(1), [panel["mse_by_customer"][i] for i in customers])
    np.testing.assert_allclose(days.mean(0), np.reshape(panel["mse_by_lead"], (4, 24)).mean(1))
    np.testing.assert_allclose(days.mean(), panel["mse"])
    return c, np.column_stack((days.mean(1), days))


def summaries(entries, outcomes):
    customers = sorted(yaml.safe_load((STUDY / "sweep.yaml").read_text())["dataset"]["unseen"])
    cells, rows = {}, []
    for key in CELLS:
        group = sorted((e for e in entries if cell(e) == key), key=lambda e: e["seed"])
        ids = [e["run_id"] for e in group]
        failed = [rid for rid in ids if outcomes[rid] == "numerical_failure"]
        row = dict(mode=key[0], heads=key[1], variant=key[2], complete=len(group)-len(failed),
                   failed_ids=" ".join(failed), run_ids=" ".join(ids))
        rows.append(row)
        if failed:
            continue
        results, values = zip(*(score(STUDY / "runs" / e["run_id"], e, customers) for e in group))
        cells[key] = x = np.stack(values)
        row.update(parameters=results[0]["parameter_count"], mse=x[:, :, 0].mean(),
                   seed_sd=x[:, :, 0].mean(1).std(ddof=1))
        for i in range(1, 5):
            row[f"day{i}"] = x[:, :, i].mean()
        for field in ("best_step", "best_val_mse", "val_mse"):
            row["mean_" + ("terminal_val_mse" if field == "val_mse" else field)] = np.mean(
                [result[field] for result in results])
    return rows, cells


def contrasts():
    """Ordered arms encode A−B or (A−B)−(C−D) in standardized MSE units."""
    for mode, h in product(MODES, HEADS):
        for variants in (PLAN["primary"], ["poly_query", "exp_query"], ["poly_base", "exp_base"],
                         ["poly_query", "poly_base"], ["exp_query", "exp_base"],
                         ["poly_coeff", "poly_query"], ["exp_temp", "exp_query"],
                         ["poly_coeff", "poly_query", "exp_temp", "exp_query"]):
            yield [(mode, h, v) for v in variants]
    for h, v in product(HEADS, VARIANTS):
        yield [("residual", h, v), ("direct", h, v)]
    for mode in MODES:
        yield [(mode, h, v) for h in (1, 4) for v in PLAN["primary"]]


def bootstrap_weights():
    # Average over the Cartesian product of independently resampled seeds and customers.
    rng = np.random.default_rng(PLAN["bootstrap_seed"])
    ns, nc = len(SEEDS), 40
    a, b = (rng.multinomial(n, np.full(n, 1/n), PLAN["resamples"]) for n in (ns, nc))
    weights = (a[:, :, None] * b[:, None, :]).reshape(len(a), -1) / (ns * nc)
    return weights


def paired(cells):
    weights = bootstrap_weights()
    ns, nc = len(SEEDS), 40
    rows = []
    for keys in contrasts():
        labels = [f"{mode}/{h}/{variant}" for mode, h, variant in keys]
        names = dict(zip("ABCD", labels))
        if any(k not in cells for k in keys):
            rows.append(dict(names, status="incomplete"))
            continue
        delta = cells[keys[0]] - cells[keys[1]]
        if len(keys) == 4:
            delta -= cells[keys[2]] - cells[keys[3]]
        lo, hi = np.quantile(weights @ delta.reshape(ns*nc, 5), [.025, .975], axis=0)
        for i, lead in enumerate(("overall", "day1", "day2", "day3", "day4")):
            d = delta[:, :, i]
            rows.append(dict(names, status="complete", lead=lead, delta_mse=d.mean(), lo=lo[i], hi=hi[i],
                             wins_seeds=int((d.mean(1) < 0).sum()), wins_customers=int((d.mean(0) < 0).sum())))
    return rows


def pooled(cells):
    """Descriptive follow-up. Keep the same five seeds and 40 customers across all settings."""
    weights = bootstrap_weights()

    def average(mode=None, variant=None):
        if len(cells) != len(CELLS):
            return np.nan
        return np.mean([value for (m, _, v), value in cells.items()
                        if (mode is None or mode == m) and (variant is None or variant == v)], axis=0)

    pairs = [("residual", "direct", average("residual"), average("direct"))]
    by_variant = {v: average(variant=v) for v in VARIANTS}
    for a, b in [("poly_coeff", "exp_temp"), ("poly_coeff", "poly_query"),
                 ("exp_temp", "exp_query"), ("poly_query", "poly_base"), ("exp_query", "exp_base")]:
        pairs.append((a, b, by_variant[a], by_variant[b]))
    pairs.append(("poly_coeff - poly_query", "exp_temp - exp_query",
                  by_variant["poly_coeff"] - by_variant["poly_query"],
                  by_variant["exp_temp"] - by_variant["exp_query"]))
    rows = []
    for a, b, left, right in pairs:
        if len(cells) != len(CELLS):
            rows.append(dict(A=a, B=b, status="incomplete"))
            continue
        delta = left - right
        lo, hi = np.quantile(weights @ delta.reshape(-1, 5), [.025, .975], axis=0)
        for i, lead in enumerate(("overall", "day1", "day2", "day3", "day4")):
            rows.append(dict(A=a, B=b, status="complete", lead=lead, mean_A=left[:, :, i].mean(),
                             mean_B=right[:, :, i].mean(), delta_mse=delta[:, :, i].mean(),
                             lo=lo[i], hi=hi[i], wins_customers=int((delta[:, :, i].mean(0) < 0).sum())))
    return rows


def plot(comparisons):
    """Compare the two conditioned arms and isolate the day input to polynomial coefficients."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(10.4, 4.45), facecolor="white")
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.174, right=.97, top=.77, bottom=.22, wspace=.20)
    dark = "#172D43"
    fig.text(.03, .91, "Does conditioning on the forecast day help polynomial attention?",
             fontsize=15, fontweight="bold", color=dark)
    for ax, other, title in zip(axes, ("exp_temp", "poly_query"),
                                ("Against exp with day-dependent temperature", "Against polynomial with day in query only")):
        ax.set_title(title, fontsize=10.3, loc="left", color=dark, pad=10, fontweight="bold")
        ax.axvline(0, color="#657687", lw=1.1)
        ax.axhline(2.5, color="#D4DEE4", lw=1)
        ax.set_xlim(-5, 10)
        ax.set_ylim(-.55, 5.55)
        ax.set_xticks([-4, -2, 0, 2, 4, 6, 8, 10])
        ax.xaxis.grid(True, color="#DDE6EC", lw=.65)
        ax.set_axisbelow(True)
        labels = []
        for y, (mode, count) in zip(range(5, -1, -1), product(MODES, HEADS)):
            prefix = f"{mode}/{count}/"
            row, = [r for r in comparisons if r["A"] == prefix + "poly_coeff" and r["B"] == prefix + other
                    and "C" not in r and r.get("lead", "overall") == "overall"]
            labels.append(f"{mode.title()}    {count} head" + ("s" if count > 1 else ""))
            if row["status"] != "complete":
                ax.text(1, y, "Incomplete", va="center")
                continue
            x, left, right = [1000 * row[k] for k in ("delta_mse", "lo", "hi")]
            color = "#007A75" if right < 0 else "#BB4C24" if left > 0 else "#657687"
            ax.errorbar(x, y, xerr=[[x - left], [right - x]], fmt="o", color=color,
                        elinewidth=2, capsize=3, markersize=6)
        ax.set_yticks(range(5, -1, -1), labels if ax is axes[0] else [])
        ax.tick_params(length=0, labelsize=9.5, colors=dark, pad=5)
        ax.spines[:].set_visible(False)
    fig.text(.03, .084, "Change in standardized MSE × 1,000     ·     Left of zero favors day-dependent polynomial coefficients.",
             color=dark, fontsize=10)
    fig.text(.03, .033, "Dots show paired means. Bars show 95% bootstrap intervals over five seeds and 40 unseen customers.",
             color="#536579", fontsize=9)
    for ext in ("pdf", "png"):
        metadata = {"Creator": "Electricity forecasting study"}
        if ext == "pdf":
            metadata.update(CreationDate=None, ModDate=None)
        fig.savefig(HERE / f"conditioning.{ext}", dpi=150, metadata=metadata)


def scaled_followup(results):
    """Exploratory tests of the two-head residual gap across days and model sizes."""
    weights = bootstrap_weights()
    deltas = {}
    rows = []

    def contrast(name, delta):
        if delta is None:
            rows.append(dict(contrast=name, status="incomplete"))
            return
        lo, hi = np.quantile(weights @ delta.reshape(-1), [.025, .975])
        rows.append(dict(contrast=name, status="complete", delta_mse=delta.mean(), lo=lo, hi=hi))

    for suffix, (cells, _) in results.items():
        keys = [("residual", 2, variant) for variant in PLAN["primary"]]
        name = suffix.lstrip("_")
        if all(key in cells for key in keys):
            delta = cells[keys[0]] - cells[keys[1]]
            deltas[name] = delta[:, :, 0]
            contrast(name + "_day4_minus_day1", delta[:, :, 4] - delta[:, :, 1])
        else:
            contrast(name + "_day4_minus_day1", None)
    contrast("l12_d384_minus_l8_d256_overall",
             deltas["l12_d384"] - deltas["l8_d256"] if len(deltas) == 2 else None)
    write("two_head_residual_interactions.csv", rows)


def plot_scaled(results):
    """Use one horizontal scale for the primary contrast and the within-family control."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    fig = Figure(figsize=(10.5, 5.5), facecolor="white")
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.18, right=.975, top=.785, bottom=.185, wspace=.12)
    dark, muted = "#172D43", "#52667A"
    styles = [("_l8_d256", "6.9M", "#007A75", "o", .155),
              ("_l12_d384", "23M", "#7547A5", "D", -.155)]
    fig.text(.028, .918, "Does giving polynomial coefficients the forecast day help?",
             fontsize=14, fontweight="bold", color=dark)
    handles = [Line2D([], [], label=label, marker=marker, color=color, lw=1.7, markersize=5.5)
               for _, label, color, marker, _ in styles]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.986, .975), ncol=2,
               frameon=False, columnspacing=1.2, handlelength=1.5, handletextpad=.6, labelcolor=dark)
    for ax, other, title in zip(axes, ("exp_temp", "poly_query"),
                                ("Against Exp with day-dependent temperature", "Against Poly with day in the query only")):
        ax.set_title(title, fontsize=10.5, color=dark, pad=10, fontweight="bold")
        ax.set_xlim(-4.4, 4.4)
        ax.set_ylim(-.52, 5.52)
        ax.set_xticks([-4, -2, 0, 2, 4])
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color="#DDE6EC", lw=.7)
        ax.axhspan(-.52, 2.5, color="#F3F6FA", zorder=-2)
        ax.axvline(0, color="#62788A", lw=1)
        labels = []
        for y, (mode, count) in zip(range(5, -1, -1), product(MODES, HEADS)):
            prefix = f"{mode}/{count}/"
            labels.append(f"{mode.title()}    {count} head" + ("s" if count > 1 else ""))
            for suffix, _, color, marker, offset in styles:
                comparisons = results[suffix][1]
                row, = [r for r in comparisons if r["A"] == prefix + "poly_coeff"
                        and r["B"] == prefix + other and "C" not in r and r.get("lead", "overall") == "overall"]
                if row["status"] != "complete":
                    ax.text(.2, y + offset, "Incomplete", color=color, va="center", fontsize=8)
                    continue
                x, left, right = [1000 * row[k] for k in ("delta_mse", "lo", "hi")]
                ax.errorbar(x, y + offset, xerr=[[x - left], [right - x]], fmt=marker, color=color,
                            elinewidth=1.55, capsize=2.6, markersize=5.4)
        ax.set_yticks(range(5, -1, -1), labels if ax is axes[0] else [])
        ax.tick_params(length=0, labelsize=9.5, colors=dark, pad=6)
        ax.spines[:].set_visible(False)
    fig.text(.028, .071, "Change in standardized test MSE × 1,000     ·     Left of zero favors day-dependent polynomial coefficients.",
             fontsize=10, color=dark)
    fig.text(.028, .026, "Bars show paired 95% bootstrap intervals over five seeds and 40 unseen customers. Shading marks ridge residual forecasts.",
             fontsize=9, color=muted)
    for ext in ("pdf", "png"):
        metadata = {"Creator": "Electricity forecasting study"}
        if ext == "pdf":
            metadata.update(CreationDate=None, ModDate=None)
        fig.savefig(HERE / f"conditioning_scaled.{ext}", dpi=150, metadata=metadata)


def write(name, rows):
    with (HERE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=dict.fromkeys(k for r in rows for k in r), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, (float, np.floating)) else v for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scaled", action="store_true", help="Use the two larger forecast-day grids")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--select", type=Path, help="Create selection once from run IDs, first token per line")
    mode.add_argument("--status", action="store_true", help="Check live outcomes without writing results")
    args = parser.parse_args()
    if args.select:
        return select(args.select, args.scaled)
    selection = SCALED_SELECTION if args.scaled else SELECTION
    sel = yaml.safe_load(selection.read_text())
    if sel["analysis"] != (SCALED_PLAN if args.scaled else PLAN):
        raise ValueError("Unexpected comparison plan")
    entries = sel["runs"]
    groups = grids(entries, args.scaled)
    outcomes = {}
    for e in entries:
        rid = e["run_id"]
        run = STUDY / "runs" / rid
        record = read(run / "record.json")
        if (record["config"]["sha256"] != e["sources"]["config.yaml"]["sha256"]
                or record["run_id"] != rid):
            raise ValueError(f"Unexpected record for {rid}")
        outcomes[rid] = record["status"]
        if outcomes[rid] == "numerical_failure":
            path, = run.glob("numerical_failure_step_*.json")
            failure = read(path)
            print(rid, e["label"], "numerical_failure", failure["step"], failure["reason"])
    for suffix, group in groups.items():
        print(f"Selected {len(group)} runs{suffix.replace('_', ' ')}",
              dict(Counter(outcomes[e["run_id"]] for e in group)))
    if args.status:
        return
    if set(outcomes.values()) - {"complete", "numerical_failure"}:
        parser.error("Grid still in progress. Use --status to inspect outcomes.")
    verify_pinned_runs(ROOT, entries)
    for e in entries:
        if not recipe(STUDY / "runs" / e["run_id"], args.scaled).items() <= e.items():
            raise ValueError(f"Recipe disagrees with {e['run_id']}")
    results = {suffix: tables(group, outcomes, suffix) for suffix, group in groups.items()}
    if args.scaled:
        scaled_followup(results)
        plot_scaled(results)


def tables(entries, outcomes, suffix):
    summary, cells = summaries(entries, outcomes)
    comparisons = paired(cells)
    write(f"summary{suffix}.csv", summary)
    write(f"paired{suffix}.csv", comparisons)
    write(f"pooled{suffix}.csv", pooled(cells))
    if suffix:
        print(suffix.lstrip("_"))
    else:
        plot(comparisons)
    for row in comparisons:
        if (row.get("lead") == "overall" and row["A"].endswith("/poly_coeff")
                and row["B"].endswith("/exp_temp") and "C" not in row):
            print(f"{row['A']} minus {row['B']}   {row['delta_mse']:+.6f}  "
                  f"[{row['lo']:+.6f}, {row['hi']:+.6f}]")
    return cells, comparisons


if __name__ == "__main__":
    main()
