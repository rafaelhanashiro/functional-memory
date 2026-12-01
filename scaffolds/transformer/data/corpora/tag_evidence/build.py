"""Build packed tag-evidence corpora and verify a previously built destination."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scaffolds.transformer.data.corpora.fineweb_12b.ofm.data.packed import ResumablePackedSequenceWriter
from scaffolds.transformer.data.corpora.tag_evidence import task
from scaffolds.transformer.data.packed import load_packed_manifest

SPLITS = {"train": (1_024_000, 410), "eval": (4_096, 411)}
BLOCK_ROWS = 4096


def write_split(destination, rule, split):
    size, seed = SPLITS[split]
    rng = np.random.default_rng(seed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / split
        writer = ResumablePackedSequenceWriter(
            stage, sequence_length=task.READOUT + 2, num_sequences=size, shard_sequences=size,
            metadata={"corpus": "tag_evidence_v1", "rule": rule, "weights": task.WEIGHTS[rule],
                      "split": split, "seed": seed, "assignment_partition_seed": task.PARTITION_SEED,
                      "generation_block_rows": BLOCK_ROWS, "vocab_size": task.VOCAB_SIZE},
        )
        for start in range(0, size, BLOCK_ROWS):
            writer.write(task.batch(rng, min(size - start, BLOCK_ROWS), split, rule))
        manifest_path = writer.finish()
        if destination.exists():
            load_packed_manifest(destination / "manifest.json")
            if (destination / "manifest.json").read_bytes() != manifest_path.read_bytes():
                raise ValueError(f"Existing split differs from the reconstruction at {destination}")
        else:
            stage.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    for rule in task.WEIGHTS:
        for split in SPLITS:
            destination = args.destination / rule / split
            write_split(destination, rule, split)
            print(destination / "manifest.json")


if __name__ == "__main__":
    main()
