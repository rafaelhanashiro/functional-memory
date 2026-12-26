"""Zero-shot, univariate GIFT-Eval. See the pinned corpus README for sources."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from scaffolds.transformer.data.corpora.gift_eval.prepare import (
    BASELINE, MANIFEST, arrow_path, prepare, sha256,
)


@dataclass(frozen=True)
class Task:
    name: str
    domain: str
    seasonal_naive_mase: float
    seasonal_naive_wql: float

    @property
    def horizon(self) -> int:
        dataset, freq, term = self.name.split("/")
        if dataset.startswith("m4_"):
            return {"A": 6, "Q": 8, "M": 18, "W": 13, "D": 14, "H": 48}[freq]
        short = {"M": 12, "W": 8, "D": 30, "H": 48, "T": 48, "S": 60}[freq[-1]]
        return short * {"short": 1, "medium": 10, "long": 15}[term]

    @property
    def season(self) -> int:
        freq = self.name.split("/")[1]
        return {"10S": 360, "5T": 288, "10T": 144, "15T": 96, "H": 24,
                "D": 1, "W": 1, "M": 12, "Q": 4, "A": 1}[freq]

    def windows(self, shortest: int) -> int:
        if self.name.startswith("m4_"):
            return 1
        return min(20, max(1, math.ceil(0.1 * shortest / self.horizon)))


def tasks(root: Path | str) -> dict[str, Task]:
    root = Path(root)
    if (root / "manifest.json").read_bytes() != MANIFEST.read_bytes():
        raise ValueError("GIFT-Eval manifest differs from the pinned revision")
    if sha256(root / BASELINE) != json.loads(MANIFEST.read_bytes())["sha256"][BASELINE]:
        raise ValueError("GIFT-Eval reference results checksum mismatch")
    with (root / BASELINE).open() as f:
        table = {
            row["dataset"]: Task(row["dataset"], row["domain"],
                                 float(row["eval_metrics/MASE[0.5]"]),
                                 float(row["eval_metrics/mean_weighted_sum_quantile_loss"]))
            for row in csv.DictReader(f)
        }
    if len(table) != 97:
        raise ValueError("Expected 97 GIFT-Eval configurations")
    return table


def _series(path: Path) -> list[np.ndarray]:
    """One view per variate, independent of exogenous features."""
    import pyarrow as pa
    import pyarrow.compute as pc

    with pa.memory_map(str(path), "r") as source:
        targets = pa.ipc.open_stream(source).read_all()["target"]
        if pa.types.is_fixed_size_list(targets.type):
            targets = pc.list_flatten(targets)
        return [s.values.to_numpy(zero_copy_only=False) for s in targets]


def _origins(series, task):
    horizon = task.horizon
    windows = task.windows(min(map(len, series)))
    if any(len(row) <= windows * horizon for row in series):
        raise ValueError(f"{task.name} has insufficient history")
    # Keep similar lengths together for efficient batches of variable-length series.
    for row in sorted(series, key=len):
        for t in range(len(row) - windows * horizon, len(row), horizon):
            yield row[:t], row[t:t + horizon]


def _seasonal_error(prefix, season):
    """GluonTS seasonal error uses all history, even beyond the model context."""
    if season > len(prefix):
        season = 1
    diff = np.abs(prefix[season:] - prefix[:-season])
    valid = np.isfinite(diff)
    if not valid.any():
        return 0.0
    return float(diff.mean(where=valid, dtype=np.float64))


def rollout(predict, values, observed, horizon):
    """Only the point forecast becomes input to subsequent 128-step blocks."""
    result = []
    for offset in range(0, horizon, 128):
        y = np.asarray(predict(values, observed))
        if y.shape != (len(values), 128, 10):
            raise ValueError(f"expected [batch, 128, 10] predictions, got {y.shape}")
        if not np.isfinite(y).all():
            raise FloatingPointError("nonfinite GIFT-Eval forecast")
        result.append(y[:, :horizon - offset])
        if offset + 128 < horizon:
            size = values.shape[1]
            values = np.concatenate([values, y[:, :, 0].astype(np.float32)], axis=1)[:, -size:]
            observed = np.concatenate([observed, np.ones(y.shape[:2], bool)], axis=1)[:, -size:]
    return np.concatenate(result, axis=1)


@dataclass
class _Scores:
    point: float = 0.0
    median: float = 0.0
    quantile: float = 0.0
    magnitude: float = 0.0
    count: int = 0
    labels: int = 0

    def add(self, actual, forecasts, scales):
        observed = np.isfinite(actual)
        # Masked division in GluonTS also excludes labels with zero seasonal error
        # from MASE. They still count towards the weighted quantile loss.
        mask = observed & (scales[:, None] > 0)
        targets = np.where(observed, actual, 0.0).astype(np.float64)
        diff = targets[:, :, None] - forecasts
        scale = np.where(scales > 0, scales, 1)[:, None]
        self.point += float(np.sum(np.abs(diff[:, :, 0]) / scale, where=mask))
        self.median += float(np.sum(np.abs(diff[:, :, 5]) / scale, where=mask))
        q = np.arange(1, 10) / 10
        error = diff[:, :, 1:]
        self.quantile += float(2 * np.maximum(error * q, error * (q - 1))[observed].sum() / 9)
        self.magnitude += float(np.abs(targets).sum())
        self.count += int(mask.sum())
        self.labels += int(observed.sum())

    def result(self, task):
        if not self.count or self.magnitude <= 0:
            raise ValueError(f"{task.name} has undefined metrics")
        point, median = self.point / self.count, self.median / self.count
        wql = self.quantile / self.magnitude
        return {
            "domain": task.domain, "horizon": task.horizon, "seasonality": task.season,
            "labels": self.labels, "mase_labels": self.count,
            "point_mase": point, "median_mase": median,
            "point_mase_ratio": point / task.seasonal_naive_mase,
            "median_mase_ratio": median / task.seasonal_naive_mase,
            "wql": wql, "wql_ratio": wql / task.seasonal_naive_wql,
        }


def _score(task, series, predict, context, batch_size, bucket_patch):
    from itertools import islice

    scores = _Scores()
    windows = task.windows(min(map(len, series)))
    season = task.season
    horizon = task.horizon
    origins = _origins(series, task)
    while batch := list(islice(origins, batch_size)):
        histories, labels = zip(*batch)
        size = context
        if bucket_patch:
            # Reserve room for every feedback step, so no available history is
            # dropped just because the first block had a shorter context.
            needed = max(map(len, histories)) + ((horizon - 1) // 128) * 128
            patches = max(64, math.ceil(needed / bucket_patch))
            size = min(context, bucket_patch * (1 << (patches - 1).bit_length()))
        values = np.full((batch_size, size), np.nan, np.float32)
        for i, history in enumerate(histories):
            values[i, -len(history):] = history[-size:]
        # Duplicate the last row to avoid a separate JIT compile for tail batches.
        values[len(histories):] = values[len(histories) - 1]
        observed = np.isfinite(values)
        values[~observed] = 0
        prediction = rollout(predict, values, observed, horizon)[:len(histories)]
        scales = np.array([_seasonal_error(history, season) for history in histories])
        scores.add(np.stack(labels), prediction, scales)
    return {**scores.result(task), "windows": windows, "series": len(series)}


def _aggregate(rows):
    def geomean(values):
        if not all(math.isfinite(x) and x >= 0 for x in values):
            raise ValueError("invalid GIFT-Eval metric")
        if 0 in values:
            return 0.0
        return math.exp(math.fsum(map(math.log, values)) / len(values))

    result = {name: geomean([row[name] for row in rows])
              for name in ("point_mase_ratio", "median_mase_ratio", "wql", "wql_ratio")}
    result["wql_arithmetic"] = math.fsum(row["wql"] for row in rows) / len(rows)
    return {**result, "count": len(rows)}


def evaluate(root, predict, context, batch_size, *, configs=None, completed=None,
             on_config=None, bucket_patch=None):
    """Evaluate selected config IDs, defaulting to the complete benchmark.

    predict(values, observed) maps float32 and bool arrays [batch, time] to
    raw-scale forecasts [batch, 128, 10] (point, followed by q10 through q90).
    Callers can save each (name, row) via on_config and resume with completed,
    a mapping from IDs to rows for this exact checkpoint and evaluation setup.
    """
    root = Path(root)
    table = tasks(root)
    selected = sorted(table) if configs is None else list(configs)
    if not selected or len(set(selected)) != len(selected) or set(selected) - table.keys():
        raise ValueError("expected unique, known GIFT-Eval config IDs")
    if context < 1 or batch_size < 1 or (
        bucket_patch is not None and (bucket_patch < 1 or context % bucket_patch)
    ):
        raise ValueError("invalid context, batch size or bucket patch")
    rows = dict(completed or {})
    if set(rows) - set(selected):
        raise ValueError("completed config outside the requested evaluation")
    fingerprints = json.loads(MANIFEST.read_bytes())["sha256"]
    checked = set()
    for name in selected:
        task = table[name]
        if name in rows:
            continue
        file = arrow_path(name)
        if file not in checked and sha256(root / file) != fingerprints[file]:
            raise ValueError(f"GIFT-Eval checksum mismatch for {file}")
        checked.add(file)
        rows[name] = _score(task, _series(root / file), predict, context, batch_size, bucket_patch)
        if on_config is not None:
            on_config(name, rows[name])
    domains = sorted({row["domain"] for row in rows.values()})
    return {
        "aggregate": _aggregate(rows.values()),
        "domains": {d: _aggregate([row for row in rows.values() if row["domain"] == d])
                    for d in domains},
        "configs": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the pinned GIFT-Eval data")
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root)
    print(f"{len(tasks(args.root))} GIFT-Eval configurations ready in {args.root}")
