"""Build the paired token-lookup corpora consumed by the shared next-token trainer."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scaffolds.transformer.data.corpora.pair_lookup.task import READOUT, VOCAB_SIZE, batch
from scaffolds.transformer.data.packed import FORMAT_NAME, FORMAT_VERSION, load_packed_manifest

SPLITS = {"train": (512_000, 317), "eval": (2_048, 318)}
CONDITIONS = {"ordered": 0.0, "mixed": 0.5}
BLOCK_ROWS = 4096


def write_split(destination, condition, split):
    size, seed = SPLITS[split]
    probability = CONDITIONS[condition]
    rng = np.random.default_rng(seed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / split
        stage.mkdir()
        shard = stage / "tokens.npy"
        data = np.lib.format.open_memmap(
            shard, mode="w+", dtype=np.uint16, shape=(size, READOUT + 2)
        )
        for start in range(0, size, BLOCK_ROWS):
            stop = min(start + BLOCK_ROWS, size)
            data[start:stop] = batch(rng, stop - start, probability)["tokens"]
        data.flush()
        del data
        with shard.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest = {
            "format": FORMAT_NAME, "version": FORMAT_VERSION, "dtype": "uint16",
            "num_sequences": size, "num_tokens": size * (READOUT + 2), "sequence_length": READOUT + 2,
            "metadata": {"corpus": "pair_lookup_v1", "condition": condition, "split": split,
                         "seed": seed, "generation_block_rows": BLOCK_ROWS,
                         "reverse_probability": probability, "vocab_size": VOCAB_SIZE},
            "shards": [{"path": shard.name, "sha256": checksum, "sequence_start": 0, "num_sequences": size}],
        }
        manifest_path = stage / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        if destination.exists():
            load_packed_manifest(destination / "manifest.json")
            if (destination / "manifest.json").read_bytes() != manifest_path.read_bytes():
                raise ValueError(f"Existing corpus differs from reconstruction at {destination}")
        else:
            stage.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    for condition in CONDITIONS:
        for split in SPLITS:
            destination = args.destination / condition / split
            write_split(destination, condition, split)
            print(destination / "manifest.json")


if __name__ == "__main__":
    main()
