"""Build the Time series tables and copy the figures from the completed exploratory reports.

    python3 site/data/time_series.py
"""
import csv
import json
import shutil
from pathlib import Path

from cells import bold_lowest, number, text

SITE = Path(__file__).resolve().parents[1]
EXPLORATORY = SITE.parent / "results/exploratory"
POWER = EXPLORATORY / "electricity"
HORIZON = EXPLORATORY / "electricity_horizon"
LINEAR = EXPLORATORY / "electricity_linear"
ETTH1 = SITE.parent / "experiments/etth1/results"
METHODS = {"softmax": "Softmax", "exp": "exp",
           "static": "Static polynomial", "query": "Query polynomial"}


def read(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def one(rows, **fields):
    matches = [row for row in rows if fields.items() <= row.items()]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {fields}, found {len(matches)}")
    return matches[0]


def section(key, title, head, rows, caption):
    return dict(key=key, title=title, tables=[dict(head=head, rows=rows, caption=caption)])


def change(value, reference):
    return text(f"{value / reference - 1:+.2%}".replace("-", "−"))


def electricity():
    data = read(POWER / "summary.csv")

    def score(method, role, layers, seeds, objective="all", history=336):
        # Training context stays fixed. Only the test panel changes with history.
        row = one(data, panel=f"unseen_{history}", role=role, layers=layers, customers="241", context="336", patch="8",
                  budget="10000", seeds=seeds, mechanism=method, objective=objective,
                  degree="4" if method in ("query", "static") else "")
        return float(row["mse"])

    primary = []
    for history in (96, 192, 336):
        ridge = one(data, panel=f"unseen_{history}", role="baseline", mechanism="ridge")
        rows = []
        for method, label in METHODS.items():
            last, every = [score(method, "primary", "4", "3", obj, history) for obj in ("last", "all")]
            cells = [number(last, 5), number(every, 5)]
            bold_lowest(cells)
            rows.append([text(label), *cells, change(every, last)])
        primary.append(dict(hours=history, ridge=number(float(ridge["mse"]), 5), rows=rows))

    scaling = []
    for role, layers, size, seeds in (("constant", "4", "0.87M", "3"), ("constant", "8", "6.9M", "3"),
                                      ("constant", "12", "23M", "3"), ("confirmation", "12", "23M", "7")):
        cells = [number(score(method, role, layers, seeds), 5) for method in METHODS]
        bold_lowest(cells)
        scaling.append([text(size), text(seeds if seeds == "3" else "7 new"), *cells])
    sizes = section("scaling", "Model size with every-patch training",
                    ["Parameters", "Seeds", "Softmax", METHODS["exp"], "Static poly", "Query poly"], scaling,
                    "Bold marks the lowest MSE in each row. The last row repeats the 23M comparison with seven new seeds.")
    return dict(supervision=primary, scaling=[sizes])


# Keep the original keys for the four-layer model and its editable text.
HORIZON_SIZES = (
    ("0.87M", "", "", "Four layers, width 128"),
    ("6.9M", "_l8_d256", "-6m9", "Eight layers, width 256"),
    ("23M", "_l12_d384", "-23m", "Twelve layers, width 384"),
)
# Unprefixed keys retain the original links and editable text for the main results.
FORECASTS = {"direct": "", "residual": "residual-"}
HEADS = ("1", "2", "4")
VARIANTS = {"exp_base": "exp base", "poly_base": "Poly base", "exp_query": "exp query",
            "poly_query": "Poly query", "exp_temp": "exp temp.", "poly_coeff": "Poly coeff."}
DAY_HEAD = ["Day 1", "Day 2", "Day 3", "Day 4", "All 96 h"]


def horizon():
    result = {}
    by_setting = {mode: [[text(h)] for h in HEADS] for mode in FORECASTS}
    pooled = {mode: [text("All heads")] for mode in FORECASTS}
    coefficients = [[text(h)] for h in HEADS]
    by_day = [[text(label)] for label in DAY_HEAD]
    correction = []
    run_ids = set()
    for size, suffix, key, shape in HORIZON_SIZES:
        data = read(HORIZON / f"summary{suffix}.csv")
        average = one(read(HORIZON / f"pooled{suffix}.csv"), A="residual", B="direct",
                      status="complete", lead="overall")
        direct, residual = float(average["mean_B"]), float(average["mean_A"])
        correction.append([text(size), number(direct, 6), number(residual, 6), change(residual, direct)])
        for mode, prefix in FORECASTS.items():
            scores = [[text(label)] for label in VARIANTS.values()]
            days = [[text(label)] for label in DAY_HEAD]
            exp_total = poly_total = 0.
            for i, heads in enumerate(HEADS):
                rows = [one(data, mode=mode, heads=heads, variant=v, complete="5", failed_ids="") for v in VARIANTS]
                for row in rows:
                    ids = set(row["run_ids"].split())
                    if len(ids) != 5 or ids & run_ids:
                        raise ValueError(f"Expected five distinct paired runs for {size} {mode} {heads} {row['variant']}")
                    run_ids.update(ids)
                cells = [number(float(row["mse"]), 6 if suffix else 5) for row in rows]
                bold_lowest(cells)
                for row, cell in zip(scores, cells):
                    row.append(cell)
                exp, poly = one(rows, variant="exp_temp"), one(rows, variant="poly_coeff")
                exp_total += float(exp["mse"])
                poly_total += float(poly["mse"])
                changes = [change(float(poly[k]), float(exp[k])) for k in ("day1", "day2", "day3", "day4", "mse")]
                for row, delta in zip(days, changes):
                    row.append(delta)
                by_setting[mode][i].append(changes[-1])
                if mode == "direct":
                    query = one(rows, variant="poly_query")
                    coefficients[i].append(change(float(poly["mse"]), float(query["mse"])))
                if mode == "residual" and heads == "2":
                    for day, delta in zip(by_day, changes):
                        day.append(delta)
            # Equal head counts in both arms let the ratio of sums give the ratio of means.
            pooled[mode].append(change(poly_total, exp_total))
            result[prefix + "horizon" + key] = [
                section(prefix + "variants" + key, "Test error by attention variant",
                        ["Variant", "1 head", "2 heads", "4 heads"],
                        scores, f"{shape}. Mean test sMSE over five paired seeds. Bold marks the lowest error per column."),
                section(prefix + "days" + key, "Poly coefficients vs. exp temperature",
                        ["Horizon", "1 head", "2 heads", "4 heads"], days,
                        "Change in test sMSE relative to exp. Negative values favor Poly."),
            ]

    sizes = [size for size, *_ in HORIZON_SIZES]
    for mode, prefix in FORECASTS.items():
        result[prefix + "horizon-overview"] = [
            section(prefix + "horizon-sizes", "Forecast-day conditioning",
                    ["Heads", *sizes], [*by_setting[mode], {"cells": pooled[mode], "className": "divider"}],
                    "Change in test sMSE for Poly coefficients relative to exp temperature. Negative values favor Poly. "
                    "The last row compares mean errors across head counts."),
        ]
    result["horizon-overview"].append(
        section("coefficient-effect", "What does the day input to the coefficients add?",
                ["Heads", *sizes], coefficients,
                "Change in test sMSE relative to Poly with the day in the query alone. Negative values favor adding the day to the coefficients."))
    result["residual-horizon-overview"].append(
        section("horizon-days", "Two heads by forecast day", ["Horizon", *sizes], by_day,
                "Each day covers 24 hours. Negative values favor Poly over exp."))
    result["residual-effect"] = [
        section("residual-effect", "Effect of ridge correction on the Horizon models",
                ["Size", "Direct", "Residual", "Change"], correction,
                "Mean test sMSE over six variants, three head counts and five seeds. Change is relative to direct prediction.")
    ]
    return result


MODELS = {"exp_base": "exp", "linear": "Linear", "affine": "Static 1",
          "query1": "Poly 1", "query2": "Poly 2", "poly_base": "Poly 4", "gdn": "GDN"}


def forecast_table(mode, columns, scores):
    rows = [[text(name), *[number(scores[mode, col, model], 5) for col in columns]]
            for model, name in MODELS.items()]
    for col in range(1, len(columns) + 1):
        bold_lowest([row[col] for row in rows])
    return dict(head=["Model", *columns], rows=rows)


def differences(key, size, mode, pooled):
    rows = []
    for a, b in (("gdn", "exp_base"), ("poly_base", "exp_base"),
                 ("gdn", "poly_base"), ("query2", "query1")):
        row = [text(" − ".join(MODELS[v].replace(" ", "\u00a0") for v in (a, b)))]
        match = one(pooled, scale=size, heads="all", mode=mode, A=a, B=b,
                    status="complete", lead="overall")
        delta, lo, hi = [float(match[k]) for k in ("delta_mse", "lo", "hi")]
        row.append(text(f"{delta:+.5f}".replace("-", "−")))
        row.append(text(f"[{lo:.5f}, {hi:.5f}]".replace("-", "−")))
        rows.append(row)
    return section(key, "Paired differences", ["Models", "Δ sMSE", "95% interval"], rows,
                   "First model minus second, averaged over head counts. Paired bootstrap intervals resample seeds and customers.")


def gdn():
    data = read(LINEAR / "summary.csv")
    pooled = read(LINEAR / "pooled.csv")
    overview, result, run_ids = {}, {}, set()
    for size, suffix, key, _ in HORIZON_SIZES:
        controls = read(HORIZON / f"summary{suffix}.csv")
        scores = {}
        for model in MODELS:
            # The residual-minus-direct comparison contains both means over heads.
            pair = one(pooled, scale=size, heads="all", mode="residual-direct",
                       A=f"residual/{model}", B=f"direct/{model}", status="complete", lead="overall")
            for mode in FORECASTS:
                overview[mode, size, model] = float(pair["mean_A" if mode == "residual" else "mean_B"])
                for heads in HEADS:
                    fields = dict(mode=mode, heads=heads, variant=model, complete="5", failed_ids="")
                    row = one(data, scale=size, **fields)
                    ids = row["run_ids"].split()
                    if len(ids) != 5 or len(set(ids)) != 5 or run_ids.intersection(ids):
                        raise ValueError(f"Expected five distinct runs for {size} {mode} {heads} {model}")
                    run_ids.update(ids)
                    if model in ("exp_base", "poly_base") and ids != one(controls, **fields)["run_ids"].split():
                        raise ValueError(f"Unmatched Horizon controls for {size} {mode} {heads} {model}")
                    scores[mode, heads, model] = float(row["mse"])
        for mode, prefix in FORECASTS.items():
            detail = prefix + "gdn" + (key or "-870k")
            result[detail] = [
                differences(detail + "-diff", size, mode, pooled),
                dict(key=detail + "-heads", title="Test sMSE by head count",
                     tables=[forecast_table(mode, HEADS, scores)]),
            ]
    sizes = [size for size, *_ in HORIZON_SIZES]
    direct = forecast_table("direct", sizes, overview)
    result["gdn"] = [dict(key="gdn", title="Gated DeltaNet, polynomial attention and exp", tables=[direct])]
    result["residual-gdn"] = [dict(key="residual-gdn", title="Model comparison", layout="pair",
                                   tables=[dict(forecast_table("residual", sizes, overview), title="Ridge residual"),
                                           dict(direct, title="Direct reference")])]
    return result


def etth1():
    grid = read(ETTH1 / "grid.csv")
    ridge = one(read(ETTH1 / "temporal.csv"), period="test", mechanism="linear")
    rows = []
    for method, label in METHODS.items():
        row = one(grid, mechanism=method, context="336", horizon="96", selected="True", n_seeds="10")
        rows.append([text(label), *[number(float(row[k]), 5) for k in
                                    ("best_val_mse_mean", "test_mse_mean", "test_mse_sd", "test_mae_mean")]])
    dash = text("—", muted=True)
    rows.append([text("Ridge regression"), dash, number(float(ridge["mse_mean"]), 5),
                 dash, number(float(ridge["mae_mean"]), 5)])
    for column in (1, 2, 4):
        bold_lowest([row[column] for row in rows])
    return [section("temperature", "Transformer oil temperature on ETTh1",
                    ["Method", "Validation MSE", "Test MSE", "Seed SD", "Test MAE"], rows,
                    "Seed SD measures variation in test MSE across ten seeds. Ridge regression uses one deterministic fit.")]


if __name__ == "__main__":
    data = electricity()
    data.update(horizon(), etth1=etth1())
    data.update(gdn())
    (SITE / "data/time-series.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    figures = SITE / "figures/time-series"
    figures.mkdir(exist_ok=True)
    for path in (POWER / "degree.png", HORIZON / "conditioning.png",
                 HORIZON / "conditioning_scaled.png", ETTH1 / "grid.png"):
        target = figures / path.name
        if not target.exists() or target.read_bytes() != path.read_bytes():
            shutil.copyfile(path, target)
