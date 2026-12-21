"""Build the Time series tables and copy the figures from the completed exploratory reports.

    python3 site/data/time_series.py
"""
import csv
import json
import shutil
from pathlib import Path
from statistics import fmean

from cells import bold_lowest, number, text

SITE = Path(__file__).resolve().parents[1]
EXPLORATORY = SITE.parent / "results/exploratory"
POWER = EXPLORATORY / "electricity"
HORIZON = EXPLORATORY / "electricity_horizon"
LINEAR = EXPLORATORY / "electricity_linear"
DEGREE = EXPLORATORY / "electricity_degree_eight"
SOS = EXPLORATORY / "electricity_sos"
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
    sizes = section("scaling", "Models at fixed head width",
                    ["Size", "Seeds", "Softmax", METHODS["exp"], "Static poly", "Query poly"], scaling,
                    "Bold marks the lowest sMSE in each row. The last row repeats the 23M comparison with seven new seeds.")
    return dict(supervision=primary, scaling=[sizes])


# Keep the original keys for the four-layer model and its editable text.
HORIZON_SIZES = (
    ("0.87M", "", "", "Four layers, width 128"),
    ("6.9M", "_l8_d256", "-6m9", "Eight layers, width 256"),
    ("23M", "_l12_d384", "-23m", "Twelve layers, width 384"),
)
HEADS = ("1", "2", "4")
FAMILIES = {"poly4": "Poly 4", "poly8": "Poly 8", "sos4": "SoS 4", "sos8": "SoS 8"}
VARIANTS = {
    "exp_base": "exp base", "exp_query": "exp query", "exp_temp": "exp temp.",
    **{f"{family}_{kind}": f"{name} {label}" for family, name in FAMILIES.items()
       for kind, label in (("base", "base"), ("query", "query"), ("coeff", "coeff."))},
}
MODELS = {"exp_base": "exp", "linear": "Linear", "affine": "Static 1",
          "query1": "Poly 1", "query2": "Poly 2",
          **{f"{family}_base": name for family, name in FAMILIES.items()}, "gdn": "GDN"}
DAY_HEAD = ["Day 1", "Day 2", "Day 3", "Day 4", "All 96 h"]
HEAD_LABELS = ["1 head", "2 heads", "4 heads"]
SIZES = [size for size, *_ in HORIZON_SIZES]


def matched_scores():
    """Index the same five runs wherever a model appears, including reused controls."""
    scores, ids = {}, {}

    def add(key, run_ids, mse, days):
        runs = frozenset(run_ids.split())
        values = tuple(float(x) for x in [*days, mse])
        if len(runs) != 5 or len(run_ids.split()) != 5 or (
                key in scores and (ids[key] != runs or scores[key] != values)):
            raise ValueError(f"Inconsistent runs or scores for {key}")
        scores[key], ids[key] = values, runs

    # Each pair supplies the full set of daily scores for both sides, including Poly 8.
    for row in read(SOS / "heads.csv"):
        if row["forecast_mode"] != "direct":
            continue
        if (row["status"], row["failures"], row["pairs"], row["seeds"]) != ("complete", "", "5", "11 23 37 53 71"):
            raise ValueError(f"Incomplete SoS comparison for {row['model']}")
        for side, mse, prefix in (("model", "mse", "mse"), ("control", "mse_control", "control")):
            key = row["scale"], row["heads"], row[side]
            add(key, row[side + "_ids"], row[mse], [row[f"{prefix}_day{day}"] for day in range(1, 5)])

    linear = read(LINEAR / "summary.csv")
    for size, suffix, *_ in HORIZON_SIZES:
        horizon = read(HORIZON / f"summary{suffix}.csv")
        for head in HEADS:
            for model in set(MODELS) | set(VARIANTS):
                key = size, head, model
                if model not in ("linear", "affine", "query1", "query2") and key not in scores:
                    raise ValueError(f"Missing SoS study result for {key}")
                if model.startswith(("sos", "poly8")):
                    continue
                original = model.replace("poly4_", "poly_")
                fields = dict(mode="direct", heads=head, variant=original, complete="5", failed_ids="")
                controls = []
                if model in VARIANTS:
                    controls.append(one(horizon, **fields))
                if model in MODELS:
                    controls.append(one(linear, scale=size, **fields))
                for row in controls:
                    add(key, row["run_ids"], row["mse"], [row[f"day{day}"] for day in range(1, 5)])
    if len(set().union(*ids.values())) != 5 * len(ids):
        raise ValueError("A run appears in multiple Electricity settings")
    return scores, ids


def selectable(key, title, selector, header, choices, caption):
    return dict(key=key, title=title, selector=selector,
                tables=[dict(choice=name, head=header, rows=rows, caption=caption) for name, rows in choices])


def horizon(scores):
    result = {}

    def mean(size, model, heads=HEADS):
        return fmean(scores[size, h, model][-1] for h in heads)

    def comparison(reference):
        for label, heads in [("All heads", HEADS), *zip(HEAD_LABELS, [(h,) for h in HEADS])]:
            rows = []
            for family, name in FAMILIES.items():
                control = "exp_temp" if reference == "exp" else family + "_query"
                rows.append([text(name), *[change(mean(size, family + "_coeff", heads),
                                                 mean(size, control, heads)) for size in SIZES]])
            yield label, rows

    def daily(size):
        for family, name in FAMILIES.items():
            rows = []
            for day, label in enumerate(DAY_HEAD):
                cells = [change(scores[size, head, family + "_coeff"][day],
                                scores[size, head, "exp_temp"][day]) for head in HEADS]
                rows.append([text(label), *cells])
            yield name, rows

    result["horizon-overview"] = [
        selectable("horizon-sizes", "Day-dependent coefficients vs. exp temperature", "Head count",
                   ["Model", *SIZES], comparison("exp"),
                   "Change in test sMSE for day-dependent coefficients relative to exp with day-dependent temperature. "
                   "Negative values favor the model in the row.")
    ]
    for size, _, key, shape in HORIZON_SIZES:
        rows = [[text(label)] for label in VARIANTS.values()]
        for head in HEADS:
            cells = [number(scores[size, head, model][-1], 6) for model in VARIANTS]
            bold_lowest(cells)
            for row, cell in zip(rows, cells):
                row.append(cell)
        for i in range(3, len(rows), 3):
            rows[i] = dict(cells=rows[i], className="divider")
        result["horizon" + key] = [
            section("variants" + key, "Test error by attention variant",
                    ["Variant", *HEAD_LABELS], rows,
                    f"{shape}. Mean test sMSE over five paired seeds. Bold marks the lowest error per column."),
            selectable("days" + key, "Error by forecast day", "Model",
                       ["Horizon", *HEAD_LABELS], daily(size),
                       "Change in test sMSE for day-dependent coefficients relative to exp with day-dependent temperature."),
        ]
    result["horizon-overview"].append(
        selectable("coefficient-effect", "What does the day input to the coefficients add?", "Head count",
                   ["Model", *SIZES], comparison("query"),
                   "Change in test sMSE relative to the same model with the day in the query alone. "
                   "Negative values favor adding the day to the coefficients."))
    return result


def forecast_table(columns, get_score):
    rows = [[text(name), *[number(get_score(col, model), 5) for col in columns]]
            for model, name in MODELS.items()]
    for col in range(1, len(columns) + 1):
        bold_lowest([row[col] for row in rows])
    return dict(head=["Model", *columns], rows=rows)


def comparisons(scores, ids):
    linear = read(LINEAR / "pooled.csv")
    sos = read(SOS / "pooled.csv")
    degree = read(DEGREE / "baselines.csv")
    result = {}

    def pooled(size, model):
        return fmean(scores[size, h, model][-1] for h in HEADS)

    def differences(key, size):
        rows = []
        for a, b in (("gdn", "exp_base"), ("poly4_base", "exp_base"), ("poly8_base", "exp_base"),
                     ("sos4_base", "exp_base"), ("sos8_base", "exp_base"),
                     ("gdn", "poly4_base"), ("query2", "query1")):
            if a.startswith(("sos", "poly8")):
                fields = dict(scale=size, heads="all", forecast_mode="direct", control=b,
                              status="complete", pairs="15", failures="")
                if a == "poly8_base":
                    match = one(degree, family="query", **fields)
                    left = "degree8_ids"
                else:
                    match = one(sos, model=a, **fields)
                    left = "model_ids"
                for model, field in ((a, left), (b, "control_ids")):
                    runs = set().union(*(ids[size, h, model] for h in HEADS))
                    if runs != set(match[field].split()):
                        raise ValueError(f"Unmatched {model} runs at {size}")
            else:
                match = one(linear, scale=size, heads="all", mode="direct", A=a.replace("poly4_", "poly_"),
                            B=b.replace("poly4_", "poly_"), status="complete", lead="overall")
            delta, lo, hi = [float(match[k]) for k in ("delta_mse", "lo", "hi")]
            if abs(delta - (pooled(size, a) - pooled(size, b))) > 1e-9:
                raise ValueError(f"Wrong paired difference for {size} {a} vs. {b}")
            rows.append([text(" − ".join(MODELS[v].replace(" ", "\u00a0") for v in (a, b))),
                         text(f"{delta:+.5f}".replace("-", "−")), text(f"[{lo:.5f}, {hi:.5f}]".replace("-", "−"))])
        return section(key, "Paired differences", ["Models", "Δ sMSE", "95% interval"], rows,
                       "First model minus second, averaged over head counts. Individual bootstrap intervals resample seeds and customers.")

    for size, _, key, _ in HORIZON_SIZES:
        detail = "gdn" + (key or "-870k")
        result[detail] = [
            differences(detail + "-diff", size),
            dict(key=detail + "-heads", title="Test sMSE by head count",
                 tables=[forecast_table(HEADS, lambda h, model: scores[size, h, model][-1])]),
        ]
    direct = forecast_table(SIZES, pooled)
    result["gdn"] = [dict(key="gdn", title="Models across head counts", tables=[direct])]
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
    scores, ids = matched_scores()
    data.update(horizon(scores), etth1=etth1())
    data.update(comparisons(scores, ids))
    (SITE / "data/time-series.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    figures = SITE / "figures/time-series"
    figures.mkdir(exist_ok=True)
    for path in (POWER / "degree.png", HORIZON / "conditioning.png",
                 HORIZON / "conditioning_scaled.png", ETTH1 / "grid.png"):
        target = figures / path.name
        if not target.exists() or target.read_bytes() != path.read_bytes():
            shutil.copyfile(path, target)
