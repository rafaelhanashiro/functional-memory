"""Make paired color-game next-token streams and their finite population evaluations."""

import argparse
from itertools import permutations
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


def write_split(destination, rows, **metadata):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "data"
        writer = PackedSequenceWriter(stage, sequence_length=5, num_sequences=len(rows), shard_sequences=len(rows),
                                      metadata=dict(corpus="one_head_games_v1", vocab_size=4, draw_token=DRAW, **metadata))
        writer.write(rows)
        manifest = writer.finish()
        if destination.exists():
            load_packed_manifest(destination / "manifest.json")
            if manifest.read_bytes() != (destination / "manifest.json").read_bytes():
                raise ValueError(f"Existing corpus differs at {destination}")
        else:
            stage.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    root = parser.parse_args().destination
    for rule, weights in WEIGHTS.items():
        write_split(root / rule / "eval", population_rows(rule), split="eval", rule=rule, weights=weights)
        for seed in (0, 1, 2):
            write_split(root / rule / f"seed_{seed}" / "train", training_rows(rule, seed, TRAIN_ROWS),
                        split="train", rule=rule, weights=weights, seed=seed)


if __name__ == "__main__":
    main()
