"""Stateless LOTSA sampling for densely supervised point and quantile forecasts."""

import hashlib
import json
from pathlib import Path

import numpy as np

CORPUS = Path(__file__).parent / "corpora" / "lotsa"
SOURCES = json.loads((CORPUS / "sources.json").read_text())
SMOKE = ("HZMETRO", "m1_monthly", "m1_quarterly")
GROUPS = ("sub_daily", "weekly_monthly", "quarterly_yearly")
WEIGHTS = (0.70, 0.20, 0.10)


def names(profile):
    """A pinned allowlist. Unknown folders never become training data."""
    if profile not in ("smoke", "full"):
        raise ValueError("expected profile smoke or full")
    selected = sorted(SOURCES["corpora"]) if profile == "full" else list(SMOKE)
    forbidden = set(SOURCES["gift_eval"]) | {"solar_power", "weather"}
    if forbidden.intersection(selected) or len(SOURCES["corpora"]) != 78:
        raise ValueError("Invalid LOTSA allowlist or GIFT-Eval overlap")
    return selected


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_manifest(root):
    raw = (root / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if (manifest["schema"] != "lotsa-v1" or manifest["revision"] != SOURCES["revision"]
            or manifest["source"] != SOURCES["dataset"]
            or [c["name"] for c in manifest["corpora"]] != names(manifest["profile"])):
        raise ValueError("Unexpected LOTSA source, missing corpus or evaluation overlap")
    for c in manifest["corpora"]:
        n = c["name"]
        if (c["source_sha256"] != [s["sha256"] for s in SOURCES["corpora"][n]]
                or c["group"] not in GROUPS or c["series_slots"] < 1
                or [f["file"] for f in c["shards"]] != [f"{n}/values.f32", f"{n}/index.npy"]):
            raise ValueError(f"Unexpected metadata for LOTSA corpus {n}")
        for shard in c["shards"]:
            if (root / shard["file"]).stat().st_size != shard["size"]:
                raise ValueError(f"Wrong byte count for {shard['file']}")
    pin = "manifest.json" if manifest["profile"] == "full" else "manifest-smoke.json"
    if (CORPUS / pin).read_bytes() != raw:
        raise ValueError(f"LOTSA manifest differs from pinned {pin}")
    return manifest


def verify(root, profile):
    """Offline, exhaustive verification including data and offsets."""
    root = Path(root)
    manifest = _read_manifest(root)
    if manifest["profile"] != profile:
        raise ValueError("LOTSA profile mismatch")
    for corpus in manifest["corpora"]:
        for f in corpus["shards"]:
            if digest(root / f["file"]) != f["sha256"]:
                raise ValueError(f"Checksum mismatch for {f['file']}")
    return digest(root / "manifest.json")


def synthetic(rng, length):
    """Trend, seasonality, stable AR(1)/AR(2) noise and occasional transforms."""
    from scipy.signal import lfilter

    t = np.arange(length, dtype=np.float64)
    x = np.linspace(-1, 1, length)
    if rng.random() < 0.5:
        knots = np.linspace(-1, 1, rng.integers(2, 8))
        y = np.interp(x, knots, rng.normal(size=len(knots)))
    else:
        y = np.polynomial.polynomial.polyval(x, rng.normal(size=rng.integers(2, 5)))
    for _ in range(rng.integers(1, 4)):
        period = np.exp(rng.uniform(np.log(4), np.log(max(5, length // 2))))
        for k in range(1, rng.integers(2, 5)):
            y += rng.normal() / k * np.sin(2 * np.pi * k / period * t + rng.uniform(0, 2*np.pi))
    # Poles of the AR filter have magnitude < 1.
    a = rng.uniform(-0.85, 0.95)
    b = rng.uniform(-0.8, 0.8) if rng.random() < 0.5 else 0.
    y += lfilter([1.0], [1.0, -(a+b), a*b], rng.normal(scale=rng.uniform(.01, .5), size=length))
    if rng.random() < .1:
        y = np.exp(np.clip(y, -8, 8))
    y = (y + rng.normal(scale=2)) * np.exp(rng.uniform(-4, 6))
    if rng.random() < .1:
        y[rng.random(length) < rng.uniform(.1, .7)] = 0
    if rng.random() < .25:
        y[rng.random(length) < rng.uniform(0, .05)] = np.nan
    return y.astype(np.float32)


class _Corpus:
    def __init__(self, directory, meta):
        self.index = np.load(directory / "index.npy", mmap_mode="r", allow_pickle=False)
        self.data = np.memmap(directory / "values.f32", mode="r", dtype="<f4")
        if self.index.shape != (meta["series_slots"], 2) or self.data.size != meta["points"]:
            raise ValueError(f"Size mismatch for {directory}")

    def window(self, rng, context, horizon):
        """Sample a contiguous single-channel series. Never concatenate histories."""
        length = context + horizon
        for _ in range(100):
            lo, hi = self.index[rng.integers(len(self.index))]
            if hi - lo >= length:
                start = rng.integers(lo, hi - length + 1)
                window = self.data[start:start+length]
                split = context
            else:
                # End the available history at a patch boundary, with at least
                # two observations before it and at least one target after it.
                window = self.data[lo:hi]
                valid = np.flatnonzero(np.isfinite(window))
                left = max(valid[1]+1, len(window)-horizon)
                right = min(context, valid[-1])
                if left > right:
                    continue
                split = rng.integers(left, right+1)
            if np.isfinite(window[:split]).sum() >= 2 and np.isfinite(window[split:]).any():
                return window, context - split
        raise ValueError("Failed to sample a window with usable history and targets")


class BatchSampler:
    """One independent, reproducible draw per step. No model-specific randomness."""

    def __init__(self, root, seed=11):
        root = Path(root)
        self.manifest = _read_manifest(root)
        self.seed = seed
        self.corpora = []
        weights = []
        for group, prob in zip(GROUPS, WEIGHTS, strict=True):
            rows = [r for r in self.manifest["corpora"] if r["group"] == group]
            if not rows:
                raise ValueError(f"No series in LOTSA frequency group {group}")
            w = np.array([min(r["series_slots"], 500_000)**.35 for r in rows])
            weights.extend(prob * w / w.sum())
            self.corpora.extend(_Corpus(root / r["name"], r) for r in rows)
        self.weights = np.array(weights)

    def batch(self, step, batch_size, context, horizon):
        """Float32 values and boolean observation flags, each [B, context+horizon]."""
        if context < 2 or horizon < 1 or batch_size < 1 or step < 0:
            raise ValueError("Invalid batch dimensions or step")
        rng = np.random.default_rng([self.seed, step])
        values = np.full((batch_size, context + horizon), np.nan, dtype=np.float32)
        for row in values:
            if rng.random() < .20:
                while True:
                    row[:] = synthetic(rng, len(row))
                    if np.isfinite(row[:context]).sum() >= 2 and np.isfinite(row[context:]).any():
                        break
            else:
                corpus = self.corpora[rng.choice(len(self.corpora), p=self.weights)]
                window, offset = corpus.window(rng, context, horizon)
                row[offset:offset+len(window)] = window
        observed = np.isfinite(values)
        values[~observed] = 0
        return values, observed
