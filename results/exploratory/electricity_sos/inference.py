"""Simultaneous intervals for the pooled contrasts and exploratory mean effects."""
import csv
from itertools import product

import numpy as np

from results.exploratory.electricity_sos import report as study

SCALES = tuple(study.SCALES.values())
MODES = study.MODES


def panels():
    """Average head counts within each seed, preserving the paired customer order."""
    selection = study.paired.load(study.SELECTION)
    if selection["analysis"] != study.PLAN or selection["study"] != "experiments/electricity":
        raise ValueError("Unexpected selection or analysis settings")
    entries = selection["runs"]
    lookup = study.check(entries)
    customers = sorted(study.paired.load(study.STUDY / "sweep.yaml")["dataset"]["unseen"])
    failures = {}
    scores = {e["run_id"]: study.paired.score(e, customers, failures) for e in entries}
    if failures:
        raise ValueError(f"Simultaneous inference requires all pairs. Failures: {failures}")

    def panel(scale, mode, role):
        cells = product([scale], [mode], study.paired.HEADS, study.paired.SEEDS)
        values = np.stack([scores[lookup[role, cell]["run_id"]][0] for cell in cells])
        return values.reshape(len(study.paired.HEADS), len(study.paired.SEEDS), 40).mean(0).ravel()

    roles = sorted({e["role"] for e in entries})
    return {key: panel(*key) for key in product(SCALES, MODES, roles)}


def percent(left, right, weights):
    """Relative difference of means with a pointwise paired percentile interval."""
    draws = 100 * ((weights @ left) / (weights @ right) - 1)
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(percent=100 * (left.mean() / right.mean() - 1), percent_lo=lo, percent_hi=hi)


def simultaneous(data, weights):
    keys = [(s, m, a, b) for s, m, (a, b) in product(SCALES, MODES, study.contrasts())]
    differences = np.stack([data[s, m, a] - data[s, m, b] for s, m, a, b in keys])
    estimates = differences.mean(axis=1)
    draws = weights @ differences.T
    lower, upper = np.quantile(draws, [.025, .975], axis=0)

    # Each draw reuses the same seed and customer counts across all contrasts.
    # Calibrate one multiplier against the largest absolute standardized deviation.
    se = draws.std(axis=0, ddof=1)
    if np.any(se == 0):
        raise ValueError("A contrast has zero bootstrap variance")
    maxima = np.max(np.abs((draws - estimates) / se), axis=1)
    critical = np.quantile(maxima, .95)
    print(f"{len(keys)} pooled contrasts, simultaneous 95% multiplier {critical:.6f}")
    for i, (s, m, a, b) in enumerate(keys):
        delta, margin = estimates[i], critical * se[i]
        yield dict(scale=s, forecast_mode=m, model=a, control=b, delta_mse=delta,
                   pointwise_lo=lower[i], pointwise_hi=upper[i],
                   simultaneous_lo=delta - margin, simultaneous_hi=delta + margin,
                   **percent(data[s, m, a], data[s, m, b], weights))


def aggregate(data, weights):
    """Pool matched configurations before taking ratios. No simultaneous adjustment."""
    degrees, days = study.DEGREES, study.DAYS.values()
    variants = list(product(degrees, days))
    groups = {
        "sos_vs_poly": [(f"sos{d}_{day}", f"poly{d}_{day}") for d, day in variants],
        "sos_vs_exp": [(f"sos{d}_{day}", study.EXP[day]) for d, day in variants],
        "sos_vs_gdn": [(f"sos{d}_{day}", "gdn") for d, day in variants],
        "degree8_vs_4": [(f"sos8_{day}", f"sos4_{day}") for day in days],
        "query_vs_base": [(f"sos{d}_query", f"sos{d}_base") for d in degrees],
        "coeff_vs_query": [(f"sos{d}_coeff", f"sos{d}_query") for d in degrees],
        "coeff_vs_base": [(f"sos{d}_coeff", f"sos{d}_base") for d in degrees],
    }
    for scale, mode, name in product((*SCALES, "all"), (*MODES, "all"), groups):
        scales = SCALES if scale == "all" else (scale,)
        modes = MODES if mode == "all" else (mode,)
        cells = list(product(scales, modes, groups[name]))
        left = np.mean([data[s, m, a] for s, m, (a, _) in cells], axis=0)
        right = np.mean([data[s, m, b] for s, m, (_, b) in cells], axis=0)
        yield dict(scale=scale, forecast_mode=mode, contrast=name, comparisons=len(cells),
                   mse=left.mean(), mse_control=right.mean(), **percent(left, right, weights))


def write(name, rows):
    rows = list(rows)
    with (study.HERE / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


if __name__ == "__main__":
    data = panels()
    weights = study.paired.weights(len(study.paired.SEEDS))
    write("simultaneous.csv", simultaneous(data, weights))
    write("aggregate.csv", aggregate(data, weights))
