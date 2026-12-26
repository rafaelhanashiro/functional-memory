"""Download and pack the allowlisted LOTSA shards. No network access during training."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import tempfile
import time
import urllib.request

import numpy as np

from .lotsa import SOURCES, digest, names


def fetch(cache, source):
    """Verify the upstream LFS digest on fresh downloads and after interruption."""
    dest = cache / source["file"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and digest(dest) == source["sha256"]:
        return dest
    url = (f"https://huggingface.co/datasets/{SOURCES['dataset']}/resolve/"
           f"{SOURCES['revision']}/{source['file']}")
    temp = dest.with_suffix(".part")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as res, temp.open("wb") as f:
                shutil.copyfileobj(res, f, length=1024 * 1024)
            if temp.stat().st_size != source["size"] or digest(temp) != source["sha256"]:
                raise OSError(f"Bad source digest for {source['file']}")
            temp.replace(dest)
            return dest
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def _group(freq):
    if freq.startswith(("A", "Y", "Q")):
        return "quarterly_yearly"
    if freq.startswith(("W", "M")) and freq != "MIN":
        return "weekly_monthly"
    return "sub_daily"


def series(batch):
    """Return a contiguous float buffer and channel boundaries, preserving missingness."""
    import pyarrow as pa

    target = batch["target"]
    if pa.types.is_fixed_size_list(target.type):
        # A multivariate target is [channel, time]. Flatten channels only.
        target = target.flatten()
    if not (pa.types.is_list(target.type) or pa.types.is_large_list(target.type)):
        raise TypeError(f"Unexpected LOTSA target type {target.type}")
    offsets = np.asarray(target.offsets, dtype=np.int64)
    if target.null_count:
        raise ValueError("Expected present sequences, possibly with missing elements")
    values = target.flatten().to_numpy(zero_copy_only=False).astype("<f4", copy=False)
    return values, offsets - offsets[0]


def _write_index(path, indices):
    with path.open("wb") as f:
        np.save(f, np.concatenate(indices).astype("<i8"), allow_pickle=False)


def pack(root, cache, name):
    import pyarrow as pa

    work = root / name
    work.mkdir(exist_ok=True)
    path = work / "values.f32"
    index = work / "index.npy"
    metadata = work / "shard.json"
    inputs = SOURCES["corpora"][name]
    if metadata.exists():
        old = json.loads(metadata.read_text())
        if (old["source_sha256"] == [s["sha256"] for s in inputs]
                and all((root / f["file"]).is_file() and digest(root / f["file"]) == f["sha256"]
                        for f in old["shards"])):
            return old

    frequencies = set()
    offset = 0
    indices = []
    with path.with_suffix(".part").open("wb") as writer:
        for source in inputs:
            with pa.memory_map(str(fetch(cache, source)), "r") as stream:
                for batch in pa.ipc.open_stream(stream):
                    frequencies.update(batch["freq"].unique().to_pylist())
                    vals, offsets = series(batch)
                    vals.tofile(writer)
                    # Two history points plus one forecast target are required.
                    nonempty = np.diff(offsets) > 0
                    starts, ends = offsets[:-1][nonempty], offsets[1:][nonempty]
                    counts = np.add.reduceat(np.isfinite(vals), starts, dtype=np.int64)
                    ids = np.stack([starts, ends], axis=1)[counts >= 3]
                    indices.append(ids + offset)
                    offset += vals.size
    groups = {_group(f) for f in frequencies}
    slots = sum(map(len, indices))
    if len(groups) != 1 or slots == 0:
        raise ValueError(f"Unexpected frequencies or empty corpus {name}: {frequencies}")
    path.with_suffix(".part").replace(path)
    _write_index(index, indices)
    result = {
        "name": name, "group": groups.pop(), "frequencies": sorted(frequencies),
        "series_slots": slots, "points": offset,
        "source_sha256": [s["sha256"] for s in inputs],
        "shards": [{"file": str(f.relative_to(root)), "size": f.stat().st_size,
                    "sha256": digest(f)} for f in (path, index)],
    }
    metadata.with_suffix(".part").write_text(json.dumps(result, indent=2) + "\n")
    metadata.with_suffix(".part").replace(metadata)
    print(f"Packed {name}: {slots} series slots, {offset} points", flush=True)
    return result


def prepare(root, profile, cache, workers=2):
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["profile"] != profile:
        raise ValueError("Use a new dataset directory for a different profile")
    with ThreadPoolExecutor(workers) as pool:
        packed = list(pool.map(lambda n: pack(root, cache, n), names(profile)))
    info = {"schema": "lotsa-v1", "profile": profile, "source": SOURCES["dataset"],
            "revision": SOURCES["revision"], "corpora": packed}
    manifest.with_suffix(".part").write_text(json.dumps(info, indent=2) + "\n")
    manifest.with_suffix(".part").replace(manifest)
    print(f"{manifest}  {digest(manifest)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--profile", choices=["full", "smoke"], required=True)
    parser.add_argument("--cache", type=Path, help="Keep verified raw Arrow shards here")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--verify", action="store_true", help="Verify all files offline")
    args = parser.parse_args()
    if args.verify:
        from .lotsa import verify
        print(f"{args.root / 'manifest.json'}  {verify(args.root, args.profile)}")
    elif args.cache:
        prepare(args.root, args.profile, args.cache, args.workers)
    else:
        with tempfile.TemporaryDirectory() as cache:
            prepare(args.root, args.profile, Path(cache), args.workers)


if __name__ == "__main__":
    main()
