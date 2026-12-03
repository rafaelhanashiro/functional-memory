"""Make paired color-game next-token streams and their finite population evaluations."""

import argparse
import filecmp
import hashlib
from itertools import permutations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scaffolds.transformer.data.corpora.fineweb_12b.ofm.data.packed import PackedSequenceWriter
from scaffolds.transformer.data.packed import load_packed_manifest


WEIGHTS = {"independent": (1, 3, 9), "redundant": (1, 9, 9)}
ORDERS = np.asarray(list(permutations(range(3))), dtype=np.uint16)
TRAIN_ROWS = 16_000 * 64
DRAW = 3


def pack(orders, answer_positions):
    rows = np.empty((len(orders), 5), dtype=np.uint16)
    rows[:, :3] = orders
    rows[:, 3] = DRAW
    rows[:, 4] = orders[np.arange(len(orders)), answer_positions]
    return rows


def training_rows(rule, seed, size):
    order_seed, label_seed = np.random.SeedSequence(seed).spawn(2)
    order_rng = np.random.Generator(np.random.PCG64(order_seed))
    label_rng = np.random.Generator(np.random.PCG64(label_seed))
    orders = ORDERS[order_rng.integers(len(ORDERS), size=size)]
    weights = np.array(WEIGHTS[rule])
    answer_positions = np.searchsorted(np.cumsum(weights)[:-1] / weights.sum(), label_rng.random(size), side="right")
    return pack(orders, answer_positions)


def population_rows(rule):
    weights = WEIGHTS[rule]
    return pack(np.repeat(ORDERS, sum(weights), axis=0),
                np.tile(np.repeat(np.arange(3), weights), len(ORDERS)))


def write_split(destination, rows, *, checksum=False, expected_sha256=None, **metadata):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "data"
        writer = PackedSequenceWriter(stage, sequence_length=5, num_sequences=len(rows), shard_sequences=len(rows),
                                      metadata=dict(corpus="one_head_games_v1", vocab_size=4, draw_token=DRAW, **metadata))
        writer.write(rows)
        manifest = writer.finish()
        description = json.loads(manifest.read_bytes())
        shard, = description["shards"]
        generated = stage / shard["path"]
        if checksum or expected_sha256:
            with generated.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            if expected_sha256 is not None and digest != expected_sha256:
                raise ValueError(f"Generated shard differs from the construction checksum for {destination}")
        if checksum:
            shard["sha256"] = digest
            manifest.write_text(json.dumps(description, indent=2, sort_keys=True) + "\n")
        if destination.exists():
            load_packed_manifest(destination / "manifest.json")
            if manifest.read_bytes() != (destination / "manifest.json").read_bytes():
                raise ValueError(f"Existing corpus differs at {destination}")
            if not filecmp.cmp(destination / shard["path"], generated, shallow=False):
                raise ValueError(f"Existing shard differs from its reconstruction at {destination}")
        else:
            stage.rename(destination)


def verify_prefix(source, expected_manifest, extended_rows):
    manifest_path, manifest = load_packed_manifest(source / "manifest.json")
    if manifest_path.read_bytes() != expected_manifest.read_bytes():
        raise ValueError(f"Original manifest differs from its committed copy: {manifest_path}")
    shard, = manifest["shards"]
    original = np.load(source / shard["path"], mmap_mode="r", allow_pickle=False)
    prefix = extended_rows[:manifest["num_sequences"]]
    if (original.dtype != prefix.dtype or original.shape != prefix.shape
            or not np.array_equal(original.view(np.uint8), prefix.view(np.uint8))):
        raise ValueError("Extended stream differs from the original training rows")


def extend_independent_seed_one(root, hashes):
    relative = Path("independent/seed_1")
    rows = training_rows("independent", 1, 48_000 * 64)
    original_manifest = Path(__file__).parent / relative / "train/manifest.json"
    verify_prefix(root / relative / "train", original_manifest, rows)
    split = relative / "train_48000"
    write_split(root / split, rows, checksum=True, expected_sha256=hashes[str(split/"shard-00000.npy")], split="train",
                rule="independent", weights=WEIGHTS["independent"], seed=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--extended", action="store_true",
                        help="Extend the existing independent seed 1 training split to 48,000 updates")
    args = parser.parse_args()
    root = args.destination
    hashes = json.loads(Path(__file__).with_name("construction.json").read_bytes())["shard_sha256"]
    if args.extended:
        extend_independent_seed_one(root, hashes)
        return
    for rule, weights in WEIGHTS.items():
        write_split(root / rule / "eval", population_rows(rule), split="eval", rule=rule, weights=weights,
                    expected_sha256=hashes[f"{rule}/eval/shard-00000.npy"])
        for seed in (0, 1, 2):
            write_split(root / rule / f"seed_{seed}" / "train", training_rows(rule, seed, TRAIN_ROWS),
                        split="train", rule=rule, weights=weights, seed=seed,
                        expected_sha256=hashes[f"{rule}/seed_{seed}/train/shard-00000.npy"])


if __name__ == "__main__":
    main()
