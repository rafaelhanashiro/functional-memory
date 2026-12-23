"""Build the split-variance Electricity tables and the independent ETTh1 table.

    python3 site/data/time_series.py
"""
import argparse
import csv
import json
import shutil
from pathlib import Path
from statistics import fmean, stdev

from cells import bold_lowest, number, text
from electricity_runs import HEADS, HISTORIES, RATES, SEEDS, SIZES, SIZE_SEEDS, TPA, load

SITE = Path(__file__).resolve().parents[1]
ETTH1 = SITE.parent / "experiments/etth1/results"
METHODS = {"softmax": "Softmax", "exp": "exp",
           "static": "Static polynomial", "query": "Query polynomial"}
MODELS = {"softmax": "Softmax", "exp": "Exp", "linear": "Fixed linear", "gdn": "GDN",
          "query4": "Query (<var>m</var> = 4)", "query8": "Query (<var>m</var> = 8)",
          "sos4": "SoS 4", "sos8": "SoS 8", **TPA}
DAYS = {m: label for m, label in MODELS.items() if m != "gdn"}
# Keep the pooled day effect on the same eight models across every size and day.
DAY_POOL = tuple(m for m in DAYS if m != "b1_l1")
EXTRA = {m: "temp" if m in ("exp", "softmax") else "coeff" for m in DAYS if m != "linear"}
RATES_TESTED = (0.0001, 0.001)
SCALES = [("All sizes", tuple(SIZES)), *((label, (l,)) for l, label in SIZES.items())]
POLYNOMIALS = (*TPA, "sos4", "sos8", "query4", "query8")
BASELINES = ("softmax", "exp", "linear", "gdn")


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


def selectable(key, title, selector, head, choices, caption):
    return dict(key=key, title=title, selector=selector,
                tables=[dict(choice=name, head=head, rows=rows, caption=caption) for name, rows in choices])


def change(value, reference):
    return text(f"{value / reference - 1:+.2%}".replace("-", "−"))


def average(vectors):
    """Average matched settings within each seed before calculating uncertainty."""
    return [fmean(values) for values in zip(*vectors, strict=True)]


def paired_interval(differences):
    """Two-sided 95% Student interval on one paired difference per seed."""
    n = len(differences)
    critical = {5: 2.7764451052, 10: 2.2621571629}  # n - 1 degrees of freedom
    if n not in critical:
        raise ValueError("Intervals require five or ten matched seeds")
    mean = fmean(differences)
    return mean, critical[n] * stdev(differences) / n**0.5


def paired(label, left, right):
    differences = [a - b for a, b in zip(left, right, strict=True)]
    mean, radius = paired_interval(differences)
    return [text(label), text(f"{mean:+.6f}".replace("-", "−")),
            text(f"[{mean - radius:.6f}, {mean + radius:.6f}]".replace("-", "−")),
            text(f"{sum(d < 0 for d in differences)}/{len(differences)}")]


def reduction(model, reference):
    """Express the mean and both endpoints as percentages of the same baseline mean."""
    differences = [b - a for a, b in zip(model, reference, strict=True)]
    mean, radius = paired_interval(differences)
    scale = 100 / fmean(reference)
    return dict(gain=scale * mean, low=scale * (mean - radius), high=scale * (mean + radius),
                wins=sum(d > 0 for d in differences))


def size_results(runs, ridge, models=MODELS):
    """Compare exactly the models included in the caller's pinned selection."""
    polynomials = [m for m in POLYNOMIALS if m in models]
    references = (*BASELINES, "b1")
    errors = {l: {m: [s.mse for s in runs(m, l, l // 2, n=len(seeds))] for m in models}
              for l, seeds in SIZE_SEEDS.items()}
    rows = matrix(models, lambda m: [fmean(errors[l][m]) for l in SIZES])
    heads = ["Model", *(f'{label}<span class="sub">{len(SIZE_SEEDS[l])} seeds</span>'
                        for l, label in SIZES.items())]
    scaling = section("size-results", "Scaling model size", heads, rows,
                      "Mean test sMSE on 40 unseen customers. Bold marks the lowest mean in each column. "
                      f"Standalone Ridge scores {ridge[336]:.6f} with the same 336 hours of history.")
    original = section("model-size", "Three seeds shared across sizes", ["Model", *SIZES.values()],
                       matrix(models, lambda m: [fmean(errors[l][m][:3]) for l in SIZES]),
                       "Test sMSE for seeds 11, 23 and 37. These runs also enter the expanded comparison.")

    def group(members):
        return {m: MODELS[m] for m in members}

    comparisons = []
    for l, label in SIZES.items():
        values = errors[l]
        comparisons.append(dict(
            size=label, seeds=len(SIZE_SEEDS[l]),
            polynomial=min(polynomials, key=lambda m: fmean(values[m])),
            baseline=min(BASELINES, key=lambda m: fmean(values[m])),
            pairs={m: {b: reduction(values[m], values[b]) for b in references} for m in polynomials},
        ))
    return dict(scaling=[scaling], original=[original],
                reductions=dict(models=group(polynomials), baselines=group(BASELINES),
                                references=group(references), sizes=comparisons))


def matrix(models, values):
    rows = [[text(label), *[number(v, 6) for v in values(m)]] for m, label in models.items()]
    for column in zip(*[row[1:] for row in rows], strict=True):
        bold_lowest(column)
    return rows


def electricity(data):
    ridge, = data["ridge", 0, 0, "base", "fit", 0, False]

    def runs(m, l, h, variant="base", *, objective="all", rate=None, constant=True, n=5):
        group = data[m, l, h, variant, objective, rate or RATES[l], constant][:n]
        if len(group) != n or (constant and None in group):
            raise ValueError(f"Incomplete group for {m}, {l}, {h}, {variant}")
        return group

    def scores(m, v="base", sizes=SIZES, heads=HEADS, day=None):
        if m == "b1_l1" and v != "base" and any(
                (m, l, h, v, "all", RATES[l], True) not in data for l in sizes for h in heads):
            return None
        return average([[s.mse if day is None else s.days[day] for s in runs(m, l, h, v)]
                        for l in sizes for h in heads])

    supervision = []
    for history in HISTORIES:
        rows = []
        for m, label in {**MODELS, "static4": "Static 4"}.items():
            last, every = [fmean(s.contexts[history] for s in runs(m, 4, 2, objective=obj, n=3))
                           for obj in ("last", "all")]
            cells = [number(last, 5), number(every, 5)]
            bold_lowest(cells)
            rows.append([text(label), *cells, change(every, last)])
        supervision.append(dict(hours=history, ridge=number(ridge[history], 5), rows=rows))

    heads = selectable("head-count", "Changing the number of heads", "Model size",
                       ["Model", "1 head", "2 heads", "4 heads"],
                       [(label, matrix(MODELS, lambda m: [fmean(scores(m, sizes=[l], heads=[h])) for h in HEADS]))
                        for l, label in SIZES.items()],
                       "Five paired seeds per setting. Bold marks the lowest mean in each column.")
    intervals = selectable("base-pairs", "Paired differences", "Model size",
                           ["Comparison", "Δ sMSE", "95% interval", "Lower"],
                           [(label, [paired(name + " − Exp", scores(m, sizes=[l]), scores("exp", sizes=[l]))
                                     for m, name in MODELS.items() if m != "exp"] +
                             [paired(f"{MODELS[m + '8']} − {MODELS[m + '4']}", scores(m + "8", sizes=[l]), scores(m + "4", sizes=[l]))
                              for m in ("query", "sos")] +
                             [paired("TPA (L1) − TPA (L2)", scores("b1_l1", sizes=[l]), scores("b1", sizes=[l]))])
                            for l, label in SIZES.items()],
                           "First model minus second. Lower counts seeds favoring the first model.")
    return dict(supervision=supervision, **size_results(runs, ridge), heads=[heads], differences=[intervals],
                **horizon(scores), **coordinate(runs))


def horizon(scores):
    def mean_cell(group):
        return number(fmean(group), 6) if group is not None else text("Pending", muted=True)

    def by_model(sizes):
        rows = []
        for m, label in DAYS.items():
            variants = ["base", "query"] + ([EXTRA[m]] if m in EXTRA else [])
            cells = [mean_cell(scores(m, v, sizes)) for v in variants]
            if all("value" in cell for cell in cells):
                bold_lowest(cells)
            if m not in EXTRA:
                cells.append(text("—", muted=True))
            rows.append([text(label), *cells])
        return rows

    def by_day(sizes):
        rows = []
        for day in range(4):
            base, query = [fmean(average([scores(m, v, sizes, day=day) for m in DAY_POOL]))
                           for v in ("base", "query")]
            rows.append([text(f"Day {day + 1}"), number(base, 6), number(query, 6), change(query, base)])
        return rows

    def comparisons(sizes):
        def difference(label, m, v, other, control):
            left, right = scores(m, v, sizes), scores(other, control, sizes)
            if left is None or right is None:
                return [text(label), text("Pending", muted=True), text("—", muted=True), text("—", muted=True)]
            return paired(label, left, right)
        rows = [difference(MODELS[m] + " · " + v, m, v, m, "query") for m, v in EXTRA.items()]
        for m, name in TPA.items():
            rows += [difference(f"{name} coeff − Exp temp", m, "coeff", "exp", "temp"),
                     difference(f"{name} query − Exp query", m, "query", "exp", "query")]
        return rows

    def variants(l):
        rows = []
        for m, label in DAYS.items():
            for v in ["base", "query"] + ([EXTRA[m]] if m in EXTRA else []):
                cells = [mean_cell(scores(m, v, [l], [h])) for h in HEADS]
                variant = "day in query" if v == "query" else v
                rows.append([text(f"{label} · {variant}"), *cells])
        for col in range(1, 4):
            bold_lowest([row[col] for row in rows])
        return [dict(cells=row, className="divider") if i and "· base" in row[0]["text"] else row
                for i, row in enumerate(rows)]

    def query_effect(l):
        base, query = [fmean(average([scores(m, v, [l]) for m in DAY_POOL])) for v in ("base", "query")]
        return [text(SIZES[l]), number(base, 6), number(query, 6), change(query, base)]

    return {
        "day-effect": [section("day-effect", "Does the forecast day help?", ["Size", "Base", "Day in query", "Change"],
                               [query_effect(l) for l in SIZES],
                               "Equal weight for each of eight models, three head counts and five seeds. "
                               "Negative changes mean lower error than base.")],
        "horizon": [selectable("day-models", "Test sMSE by model", "Model size",
                               ["Model", "Base", "Day in query", "Day in query + extra"],
                               [(label, by_model(ll)) for label, ll in SCALES],
                               "Extra means temperature for Exp and Softmax, coefficients for the polynomials. "
                               "Bold marks the lowest mean in each row."),
                    selectable("forecast-days", "Error by forecast day", "Model size",
                               ["Forecast", "Base", "Day in query", "Change"],
                               [(label, by_day(ll)) for label, ll in SCALES],
                               "Each day averages 24 leads with the same test variance used for all 96 hours. "
                               "Change is relative to base.")],
        "day-pairs": [selectable("day-pairs", "Paired effects of day conditioning", "Model size",
                                 ["Comparison", "Δ sMSE", "95% interval", "Lower"],
                                 [(label, comparisons(ll)) for label, ll in SCALES],
                                 "Within each model, we subtract query alone from query plus the extra input. "
                                 "The final four rows compare the two TPA variants with Exp. Lower counts seeds with a negative difference.")],
        "variants": [selectable("day-heads", "All variants by head count", "Model size",
                                ["Variant", "1 head", "2 heads", "4 heads"],
                                [(label, variants(l)) for l, label in SIZES.items()],
                                "Five seeds per column and variant. Bold marks the lowest mean in each column.")],
    }

def coordinate(runs):
    def pair(m, l, obj="all", rate=None):
        return [runs(m, l, l // 2, objective=obj, rate=rate, constant=on, n=3) for on in (False, True)]

    def primary(l):
        rows = []
        for m, label in MODELS.items():
            off, on = pair(m, l)
            failures = off.count(None)
            means = [number(fmean(r.mse for r in group), 6)
                     if None not in group else text("—", muted=True) for group in (off, on)]
            bold_lowest(means)
            rows.append([text(label), *means, text(f"{failures}/3")])
        return rows

    def extended():
        rows = []
        for m, label in MODELS.items():
            groups = [pair(m, l, obj, rate) for l in (4, 8)
                      for obj in ("all", "last") for rate in RATES_TESTED]
            counts = [sum(g[i].count(None) for g in groups) for i in range(2)]
            rows.append([text(label), *[text(f"{count}/24") for count in counts]])
        return rows

    def tpa_rows(l):
        rows = []
        for model, label in TPA.items():
            off, on = pair(model, l)
            for s, a, b in zip(SEEDS[:3], off, on, strict=True):
                rows.append([text(label), text(str(s)), number(a.mse, 6), number(b.mse, 6),
                             text(f"{a.gradient:.4g}"), text(f"{b.gradient:.4g}")])
        return rows

    return {
        "coordinate": [selectable("coordinate", "The constant input coordinate", "Model size",
                                  ["Model", "Without 1", "With 1", "Failed without"],
                                  [(SIZES[l], primary(l)) for l in (4, 8)],
                                  "Mean test sMSE over three seeds. A dash marks an incomplete mean. "
                                  "All runs with the constant succeeded."),
                       selectable("b1-stability", "TPA gradients and test error", "Model size",
                                  ["Model", "Seed", "sMSE off", "sMSE on", "Peak off", "Peak on"],
                                  [(label, tpa_rows(l)) for l, label in SIZES.items()],
                                  "Peak is the largest gradient norm before clipping in the first 500 updates. "
                                  "Off omits the constant. On includes it.")],
        "failures": [section("stability", "Numerical failures across both training objectives",
                             ["Model", "Without 1", "With 1"], extended(),
                             "24 pairs per model. Each pair shares its size, objective, peak rate and seed.")],
    }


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", default=[SITE.parent / "experiments/electricity/runs"],
                        help="Electricity run directories containing the pinned IDs, possibly across checkouts")
    from electricity_ablations import ablations

    roots = parser.parse_args().runs
    data = electricity(load(roots))
    data["ablations"] = ablations(roots)
    data["etth1"] = etth1()
    (SITE / "data/time-series.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    grid = SITE / "figures/time-series/grid.png"
    grid.parent.mkdir(exist_ok=True)
    if not grid.exists() or grid.read_bytes() != (ETTH1 / "grid.png").read_bytes():
        shutil.copyfile(ETTH1 / "grid.png", grid)
