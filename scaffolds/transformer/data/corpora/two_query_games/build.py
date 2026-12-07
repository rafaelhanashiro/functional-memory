"""Build mixed-query color prompts, sampled training answers, and exact population evaluation."""

import argparse
import hashlib
from itertools import permutations
import json
from math import lcm
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scaffolds.transformer.data.corpora.fineweb_12b.ofm.data.packed import PackedSequenceWriter
from scaffolds.transformer.data.packed import load_packed_manifest


CORPUS = "two_query_games_v1"
RULES = ("redundant", "independent")
DRAW_TOKENS = {"redundant": 3, "independent": 4}
WEIGHTS = {"redundant": (1, 9, 9), "independent": (1, 3, 9)}
ORDERS = np.asarray(list(permutations(range(3))), dtype=np.uint16)
TRAIN_ROWS = 48_000 * 64
EXTENDED_ROWS = 96_000 * 64
POPULATION_PER_PROMPT = lcm(*(sum(weights) for weights in WEIGHTS.values()))


def answer_counts(rule):
    weights = np.array(WEIGHTS[rule])
    return weights * (POPULATION_PER_PROMPT // weights.sum())


def pack(orders, queries, positions):
    rows = np.empty((len(orders), 5), dtype=np.uint16)
    rows[:, :3] = orders
    rows[:, 3] = queries
    rows[:, 4] = orders[np.arange(len(orders)), positions]
    return rows


def training_rows(seed, size):
    order_seed, query_seed, answer_seed = np.random.SeedSequence(seed).spawn(3)
    order_rng = np.random.Generator(np.random.PCG64(order_seed))
    query_rng = np.random.Generator(np.random.PCG64(query_seed))
    answer_rng = np.random.Generator(np.random.PCG64(answer_seed))
    orders = ORDERS[order_rng.integers(len(ORDERS), size=size)]
    rule_ids = query_rng.integers(len(RULES), size=size)
    queries = np.array([DRAW_TOKENS[rule] for rule in RULES])[rule_ids]
    tickets = answer_rng.integers(POPULATION_PER_PROMPT, size=size)
    thresholds = np.array([answer_counts(rule).cumsum()[:2] for rule in RULES])
    positions = (tickets >= thresholds[rule_ids, 0]).astype(np.intp)
    positions += tickets >= thresholds[rule_ids, 1]
    return pack(orders, queries, positions)


def population_rows():
    orders = np.repeat(ORDERS, POPULATION_PER_PROMPT, axis=0)
    return np.concatenate([
        pack(orders, DRAW_TOKENS[rule], np.tile(np.repeat(np.arange(3), answer_counts(rule)), len(ORDERS)))
        for rule in RULES
    ])


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_split(stage, rows, split, seed=None):
    metadata = dict(corpus=CORPUS, split=split, vocab_size=5, draw_tokens=DRAW_TOKENS, weights=WEIGHTS)
    if seed is not None:
        metadata["seed"] = seed
    writer = PackedSequenceWriter(stage, sequence_length=5, num_sequences=len(rows),
                                  shard_sequences=len(rows), metadata=metadata)
    writer.write(rows)
    manifest = writer.finish()
    description = json.loads(manifest.read_bytes())
    shard, = description["shards"]
    shard["sha256"] = sha256(stage / shard["path"])
    manifest.write_text(json.dumps(description, sort_keys=True, indent=2) + "\n")
    return manifest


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


def construct(root):
    source = Path(__file__).parent
    record = json.loads((source / "construction.json").read_bytes())
    splits = [("eval", None, None), *((f"seed_{seed}/train", seed, TRAIN_ROWS) for seed in range(3)),
              *((f"seed_{seed}/train_96000", seed, EXTENDED_ROWS) for seed in (1, 2))]
    for relative, seed, size in splits:
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as tmp:
            stage = Path(tmp) / "data"
            rows = population_rows() if seed is None else training_rows(seed, size)
            if size == EXTENDED_ROWS:
                original = Path(f"seed_{seed}/train")
                verify_prefix(root / original, source / original / "manifest.json", rows)
            manifest = write_split(stage, rows, "eval" if seed is None else "train", seed)
            shard, = json.loads(manifest.read_bytes())["shards"]
            if (manifest.read_bytes() != (source / relative / "manifest.json").read_bytes()
                    or shard["sha256"] != record["shard_sha256"][f"{relative}/{shard['path']}"]):
                raise ValueError(f"Reconstructed split differs from the committed record at {relative}")
            if destination.exists():
                if ((destination / "manifest.json").read_bytes() != manifest.read_bytes()
                        or sha256(destination / shard["path"]) != shard["sha256"]):
                    raise ValueError(f"Existing split differs from its reconstruction at {destination}")
            else:
                stage.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    construct(parser.parse_args().destination)
