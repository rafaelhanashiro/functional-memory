"""Disjoint customer/time splits, deterministic sampling, and evaluation windows."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import io
import json

import numpy as np

from scaffolds.transformer.data.corpora.electricity import build

CORPORA = build.MANIFEST.parents[1]
CUSTOMERS = np.random.default_rng(126).permutation(321)
TRAIN_IDS, VAL_IDS, TEST_IDS = np.split(CUSTOMERS, [241, 281])
CALIBRATION, TRAIN_END, VAL_END, TEST_END = 672, 15360, 17544, 26304
LEGACY = "calibration_rms"
SPLIT_VARIANCE = "split_variance"
CONTEXTS = (96, 192, 336)
HORIZON = 96
STRIDE = 97
RIDGE = (0., 1e-6, 1e-5, 1e-4, .001, .01, .1, 1.)
ETT = {name: json.loads((CORPORA / name / "manifest.json").read_bytes()) for name in ("etth1", "etth2")}


def check_protocol(protocol):
    if protocol not in (LEGACY, SPLIT_VARIANCE):
        raise ValueError(f"Unknown Electricity scoring protocol: {protocol!r}")


def manifest():
    return {
        "customer_order": "numpy PCG64 permutation of T1 to T321, seed 126",
        "training": [f"T{i+1}" for i in TRAIN_IDS],
        "validation": [f"T{i+1}" for i in VAL_IDS],
        "unseen": [f"T{i+1}" for i in TEST_IDS],
        "split_ends_exclusive": dict(train=TRAIN_END, val=VAL_END, test=TEST_END),
        "electricity_stride": STRIDE, "ett_stride": 1,
        "window_contexts": list(CONTEXTS), "horizon": HORIZON,
        "protocols": {
            SPLIT_VARIANCE: dict(training_start=0, loss_scale="customer population SD on training split",
                                 metric_scale="customer population SD on scored targets of each split",
                                 zero_variance="exclude undefined standardized scores and report raw MSE"),
            LEGACY: dict(training_start=CALIBRATION, loss_scale="customer RMS on first 672 h",
                         metric_scale="customer population SD before training cutoff"),
        },
        "protocol_if_unspecified": LEGACY,
        "data_files": {key: {"file": v["file"], "sha256": v["sha256"],
                              "manifest_sha256": hashlib.sha256((CORPORA / key / "manifest.json").read_bytes()).hexdigest()}
                       for key, v in {"electricity": build.SOURCE, **ETT}.items()},
    }


def ett_series(root, name):
    source = ETT[name]
    raw = (root / name / source["file"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != source["sha256"]:
        raise ValueError(f"Checksum mismatch for {name}")
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    values = np.fromiter((float(r["OT"]) for r in rows), dtype=np.float32)
    if len(values) != source["rows"] or not np.isfinite(values).all():
        raise ValueError(f"Invalid temperatures for {name}")
    return values[None, :]


def read(root):
    return build.load(root / "electricity" / build.SOURCE["file"])


def rms(x):
    return np.maximum(np.sqrt(np.mean(np.square(x, dtype=np.float64), axis=1)), 1.e-3).astype(np.float32)


class Sampler:
    """Draw customers and starts uniformly with replacement, independent of device count."""
    def __init__(self, series, customers, context, *, protocol=SPLIT_VARIANCE):
        self.series = series
        self.customers = np.asarray(customers)
        self.context = context
        self.offsets = np.arange(context + HORIZON)
        if not len(customers) or not set(customers) <= set(TRAIN_IDS):
            raise ValueError("Training customers only")
        check_protocol(protocol)
        self.start = 0 if protocol == SPLIT_VARIANCE else CALIBRATION
        self.scale = np.zeros(len(series), dtype=np.float32)
        train = series[self.customers, :TRAIN_END]
        if protocol == SPLIT_VARIANCE:
            sd = train.std(axis=1, dtype=np.float64).astype(np.float32)
            if not np.isfinite(sd).all() or np.any(sd <= 0):
                raise ValueError("Training customers need positive finite training variance")
            self.scale[self.customers] = sd
        else:
            self.scale[self.customers] = rms(train[:, :CALIBRATION])

    def batches(self, seed, block, steps, size, *, random_patch=None):
        rng = np.random.default_rng([seed, block])
        position_rng = np.random.default_rng([seed, block, 1]) if random_patch else None
        for _ in range(steps):
            ids = rng.choice(self.customers, size)
            starts = rng.integers(self.start, TRAIN_END - len(self.offsets) + 1, size)
            data = self.series[ids[:, None], starts[:, None] + self.offsets]
            inputs = (data[:, :self.context], data[:, self.context:], self.scale[ids])
            if position_rng is not None:
                # Separate stream so every objective sees exactly the same windows.
                inputs += (position_rng.integers(self.context // random_patch, size=size, dtype=np.int32),)
            yield inputs


@dataclass
class Panel:
    history: np.ndarray
    targets: np.ndarray
    sd: np.ndarray
    seasonal_mae: np.ndarray
    ids: list[str]
    origins: np.ndarray
    protocol: str

    def scores(self, pred, detail=False):
        if pred.shape != self.targets.shape or not np.isfinite(pred).all():
            raise FloatingPointError("Invalid forecast")
        error = (pred.astype(np.float64) - self.targets).reshape(len(self.ids), -1, HORIZON)
        raw_mse = np.mean(np.square(error), axis=(1, 2))
        mae = np.mean(np.abs(error), axis=(1, 2))
        # A constant target has no standardized error. Keep its raw score visible,
        # use the same eligible customers for all standardized summaries.
        valid = self.sd > 0
        ids = [key for key, ok in zip(self.ids, valid, strict=True) if ok]
        sd = self.sd[valid]
        mse = raw_mse[valid] / sd ** 2
        out = {"mse": float(mse.mean()), "mae": float((mae[valid] / sd).mean()),
               "mase24": float((mae / self.seasonal_mae).mean()), "windows": len(pred)}
        if self.protocol == SPLIT_VARIANCE:
            out.update(standardized_customers=len(ids), standardized_windows=len(ids) * len(self.origins),
                       zero_variance_raw_mse={key: float(value) for key, value, ok in
                                              zip(self.ids, raw_mse, valid, strict=True) if not ok})
        if detail:
            out["mse_by_customer"] = dict(zip(ids, mse.tolist(), strict=True))
            squared = np.square(error[valid] / sd[:, None, None])
            out["mse_by_lead"] = squared.mean(axis=(0, 1)).tolist()
            days = squared.reshape(len(ids), -1, 4, 24)
            out["mse_by_customer_day"] = dict(zip(ids, days.mean(axis=(1, 3)).tolist(), strict=True))
        return out


def windows(series, rows, start, end, context, stride, reference_end, names, *, protocol=SPLIT_VARIANCE):
    """Every target lies in [start, end). Scaling here is used only for scoring."""
    origins = np.arange(start, end - HORIZON + 1, stride)
    if not len(origins) or origins[0] < context or reference_end > start or end > series.shape[1]:
        raise ValueError("Invalid evaluation split")
    raw = series[rows, :reference_end].astype(np.float64)
    check_protocol(protocol)
    seasonal = np.abs(raw[:, 24:] - raw[:, :-24]).mean(axis=1)
    if not np.isfinite(seasonal).all() or np.any(seasonal <= 0):
        raise ValueError("Degenerate reference series")
    batch = series[np.asarray(rows)[:, None, None], origins[:, None] + np.arange(-context, HORIZON)]
    flat = batch.reshape(-1, context + HORIZON)
    targets = flat[:, context:]
    # Use exactly the observations entering the numerator, pooling windows and
    # leads per customer. Gaps between disjoint forecasts do not enter the SD.
    reference = targets.reshape(len(rows), -1) if protocol == SPLIT_VARIANCE else raw
    sd = reference.std(axis=1, dtype=np.float64)
    if not np.isfinite(sd).all() or not np.any(sd > 0) or (protocol == LEGACY and np.any(sd <= 0)):
        raise ValueError("No valid standardized score for this panel")
    return Panel(flat[:, :context], targets, sd, seasonal, names, origins, protocol)


def training_ids(count, offset=0):
    """Select a contiguous block within the fixed training permutation."""
    if count <= 0 or offset < 0 or count + offset > len(TRAIN_IDS):
        raise ValueError("Customer block exceeds the training split")
    return TRAIN_IDS[offset:offset + count]


def panel(series, group, context, n_train=241, customer_offset=0, *, protocol=SPLIT_VARIANCE):
    if group in ETT:
        ends = ETT[group]["split_ends_exclusive"]
        return windows(series, [0], ends["val"], ends["test"], context, 1, ends["train"], [group],
                       protocol=protocol)
    if group == "validation":
        ids, start, end = VAL_IDS, TRAIN_END, VAL_END
    elif group == "unseen":
        ids, start, end = TEST_IDS, VAL_END, TEST_END
    elif group == "known":
        ids, start, end = training_ids(n_train, customer_offset), VAL_END, TEST_END
    else:
        raise ValueError(f"Unknown group {group}")
    return windows(series, ids, start, end, context, STRIDE, TRAIN_END, [f"T{i+1}" for i in ids],
                   protocol=protocol)


def evaluate(series, root, predict, contexts=CONTEXTS, n_train=241, customer_offset=0, *, protocol=SPLIT_VARIANCE):
    """Use identical target hours at every history length and score only the final output."""
    results = {}
    for group in ("known", "unseen", "etth1", "etth2"):
        values = series if group in ("known", "unseen") else ett_series(root, group)
        for context in contexts:
            test = panel(values, group, context, n_train, customer_offset, protocol=protocol)
            detail = group == "unseen" or (protocol == SPLIT_VARIANCE and group == "known" and context == 336)
            results[f"{group}_{context}"] = test.scores(predict(test.history, context), detail=detail)
    return results
