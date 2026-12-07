"""Measure every layer's learned attention weight functions from their capture.

The measurement reads the capture run's archives on its home cluster. For each model, layer and head it writes
the weight function over the model's own score range, the 10-90% band across query positions where the
coefficients depend on the query, and the score histogram, as compact JSON under that run. The site's Learned
polynomials page draws them from that committed measurement.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = str(min(4, max(1, int(os.environ.get(_name, "4")))))

import numpy as np

from scaffolds.records import capture_artifacts, load_run, update_record

OUTPUT = "learned_weights.json"
RANGE_QUANTILES = [.05, .95]
BAND_QUANTILES = [.1, .9]
POINTS = 101
BINS = 60


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def rounded(values) -> list[float]:
    return [float(f"{value:.4g}") for value in np.ravel(values)]


def bfloat16(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def basis(scores, *, degree: int, transform: str, prefactor: str, top: float) -> np.ndarray:
    """f(s) phi(s)^r for r = 0..m, with e^(s - top) for the prefactor e^s: a positive constant factor."""
    z = np.logaddexp(0.0, scores) if transform == "softplus" else scores
    powers = z[..., None] ** np.arange(degree + 1)
    return powers * np.exp(scores - top)[..., None] if prefactor == "exp" else powers


def gram(scores, *, degree: int, transform: str, prefactor: str, top: float) -> np.ndarray:
    """E[f(s)^2 phi(s)^(r+r')] over the scores, so that the mean square of w = c . basis is c^T G c."""
    z = np.logaddexp(0.0, scores) if transform == "softplus" else scores
    power, moments = (np.exp(2 * (scores - top)) if prefactor == "exp" else np.ones_like(scores)), []
    for _ in range(2 * degree + 1):
        moments.append(power.mean())
        power = power * z
    orders = np.arange(degree + 1)
    return np.asarray(moments)[np.add.outer(orders, orders)]


def measure_model(path: Path, row: dict) -> tuple[list[list[dict]], bool]:
    data = np.load(path)
    q, k = bfloat16(data["q"]), bfloat16(data["k"])
    coefficients = data["coefficients"].astype(np.float64)
    # A static fit replays as the same table at every query position: one function.
    per_query = not np.all(coefficients == coefficients[:, :1])
    coefficients = coefficients if per_query else coefficients[:, :1]
    layers, positions, heads, width = q.shape
    rows, cols = np.tril_indices(positions)
    causal = rows * positions + cols
    function = {"degree": row["degree"], "transform": row["score_transform"], "prefactor": row["score_prefactor"]}
    measured = []
    for layer in range(layers):
        measured.append([])
        for head in range(heads):
            # Scores as the attention core forms them, over every causal query-key pair.
            scores = ((q[layer, :, head] @ k[layer, :, head].T) / np.float32(math.sqrt(width))).ravel()[causal]
            scores = scores.astype(np.float64)
            low, high = np.quantile(scores, RANGE_QUANTILES)
            inside = scores[(scores >= low) & (scores <= high)]
            # Each query's function divided by its RMS over the scores in range: c^T G c is its mean square.
            table = coefficients[layer, :, head]
            norms = np.sqrt(np.einsum("tr,rs,ts->t", table, gram(inside, top=high, **function), table))
            if not (np.isfinite(norms).all() and np.all(norms > 0)):
                raise FloatingPointError(f"{row['role']} layer {layer} head {head}: a function has no positive RMS")
            grid = np.linspace(low, high, POINTS)
            curves = (table / norms[:, None]) @ basis(grid, top=high, **function).T
            entry = {"range": rounded([low, high]), "mean": rounded(curves.mean(axis=0)),
                     "counts": np.histogram(scores, bins=BINS, range=(low, high))[0].tolist()}
            if per_query:
                entry["band"] = [rounded(values) for values in np.quantile(curves, BAND_QUANTILES, axis=0)]
            measured[-1].append(entry)
        print(f"Measured {row['role']} layer {layer + 1}/{layers}", flush=True)
    return measured, per_query


def measure(run: Path) -> None:
    run = run.resolve()
    record = load_run(run)
    if record["status"] != "complete":
        raise ValueError("Requires a completed capture")
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    recorded = {Path(item["path"]).name: item["sha256"] for item in record["artifacts"]}
    archives = {row["role"]: run / row["archive"] for row in rows}
    hashes = {role: sha256(path) for role, path in archives.items()}
    if any(recorded.get(path.name) != hashes[role] for role, path in archives.items()):
        raise ValueError("An operand archive differs from its record")
    with ProcessPoolExecutor(max_workers=3) as pool:
        measured = dict(zip(archives, pool.map(measure_model, archives.values(), rows)))
    shape = {(row["layers"], row["heads"], row["positions"]) for row in rows}
    if len(shape) != 1:
        raise ValueError(f"The models differ in shape: {shape}")
    ((layers, heads, positions),) = shape
    result = {
        "schema_version": 1, "run_id": run.name, "config_sha256": record["config"]["sha256"],
        "analysis_script_sha256": sha256(Path(__file__)), "layers": layers, "heads": heads, "indexing": "zero_based",
        "positions": positions, "causal_pairs": positions * (positions + 1) // 2,
        "settings": {
            "weight": "w(s) = f(s) sum_r c_r phi(s)^r: phi the score transform, f the prefactor (1 or e^s)",
            "scores": "s = q.k / sqrt(d_K) for every causal pair (key at or before the query) of the first sequence",
            "range": "each model's own score quantiles", "range_quantiles": RANGE_QUANTILES,
            "normalization": "each query's function divided by its RMS over the model's scores in range",
            "band_quantiles_over_query_positions": BAND_QUANTILES, "points": POINTS, "histogram_bins": BINS},
        "models": [{key: row[key] for key in ("role", "run_id", "source", "degree", "score_transform", "score_prefactor")}
                   | {"coefficients": "per_query" if measured[row["role"]][1] else "static",
                      "archive_sha256": hashes[row["role"]]} for row in rows],
        "curves": {role: curves for role, (curves, _) in measured.items()}}
    (run / OUTPUT).write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    update_record(run, capture_artifacts(run, include_log=True))
    print(run / OUTPUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("measure").add_argument("--run", type=Path, required=True)
    arguments = parser.parse_args()
    measure(arguments.run)


if __name__ == "__main__":
    main()
