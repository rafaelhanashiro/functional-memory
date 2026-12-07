"""Generate color-valued four-bit keys with a balanced held-out query/key split."""

import argparse
from itertools import permutations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scaffolds.transformer.data.corpora.fineweb_12b.ofm.data.packed import PackedSequenceWriter
from scaffolds.transformer.data.corpora.two_query_games.build import sha256


CORPUS = "bit_pattern_games_v1"
RULES = ("extremes", "monotone")
SPLITS = ("seen", "heldout")
WEIGHTS = {"extremes": (9., 3., 1., 3., 9.), "monotone": tuple(3. ** (m / 2) for m in range(5))}
TRAIN_ROWS = 32_000 * 64
PATTERNS = np.arange(16, dtype=np.uint16)
MATCHES = np.asarray([4 - int(d).bit_count() for d in PATTERNS])
COLOR_ORDERS = np.asarray(list(permutations(range(3))), dtype=np.uint16)

# Multiplication by x modulo x^4 + x + 1. M and I + M are both invertible.
_mapped = ((PATTERNS << 1) & 15) ^ (3 * (PATTERNS >> 3))
_test_keys = _mapped[:, None] ^ np.array([0, 15, 3, 1], dtype=np.uint16)
HELDOUT = np.any(PATTERNS[None, None, :] == _test_keys[:, :, None], axis=1)
_train_triples = np.asarray([list(permutations(PATTERNS[~row], 3)) for row in HELDOUT], dtype=np.uint16)


def evaluation_prompts(split):
    """Enumerate six bijections from the three displayed keys to the colors for each key order."""
    if split not in SPLITS:
        raise ValueError(f"Unknown evaluation split {split}")
    # The offsets {0, 15, 3, 1} and their XOR with 4 are disjoint. Across queries,
    # XOR with 4 permutes the sixteen possible relative masks q XOR M(q).
    # Thus these disjoint blocks have identical ordered match-count distributions globally.
    blocks = _test_keys if split == "heldout" else _test_keys ^ 4
    prompts = []
    for query, block in enumerate(blocks):
        for keys in permutations(block, 3):
            records = 16 * COLOR_ORDERS + np.asarray(keys)
            prompts.append(np.column_stack((records, np.full(len(records), 48 + query))))
    return np.concatenate(prompts).astype(np.uint16)


def match_counts(prefixes):
    """Return one match count per displayed record, in position order."""
    rows = np.asarray(prefixes)
    return MATCHES[(rows[:, :3] % 16) ^ (rows[:, 3:4] - 48)]


def answer_probabilities(prefixes, rule):
    """Compute exact answer probabilities in red, blue, green token order."""
    rows = np.asarray(prefixes)
    weights = np.take(WEIGHTS[rule], match_counts(rows))
    answer = np.empty_like(weights)
    np.put_along_axis(answer, rows[:, :3] // 16, weights / weights.sum(axis=1, keepdims=True), axis=1)
    return answer


def sample_answers(prefixes, rule, draws):
    probs = answer_probabilities(prefixes, rule)
    answers = (draws >= probs[:, 0]).astype(np.uint16) + (draws >= probs[:, :2].sum(axis=1))
    return np.column_stack((prefixes, answers + 64)).astype(np.uint16, copy=False)


def training_batches(seed, size, rule, chunk_size=131_072):
    query_rng, keys_rng, color_rng, draw_rng = (
        np.random.Generator(np.random.PCG64(s)) for s in np.random.SeedSequence(seed).spawn(4)
    )
    for start in range(0, size, chunk_size):
        count = min(chunk_size, size - start)
        queries = query_rng.integers(16, size=count)
        keys = _train_triples[queries, keys_rng.integers(_train_triples.shape[1], size=count)]
        colors = COLOR_ORDERS[color_rng.integers(len(COLOR_ORDERS), size=count)]
        prefixes = np.column_stack((16 * colors + keys, queries + 48)).astype(np.uint16)
        yield sample_answers(prefixes, rule, draw_rng.random(count))


def training_rows(seed, size, rule):
    return np.concatenate(list(training_batches(seed, size, rule)))


def evaluation_rows(rule):
    prefixes = np.concatenate([evaluation_prompts(split) for split in SPLITS])
    # A sampled final token keeps the common packed format. Evaluation computes the exact law.
    return sample_answers(prefixes, rule, np.random.Generator(np.random.PCG64(39759)).random(len(prefixes)))


def splits():
    for rule in RULES:
        yield f"{rule}/eval", rule, None
        for seed in range(3):
            yield f"{rule}/seed_{seed}/train", rule, seed


def write_split(directory, rule, seed):
    if seed is None:
        rows = evaluation_rows(rule)
        batches, size = [rows], len(rows)
    else:
        batches, size = training_batches(seed, TRAIN_ROWS, rule), TRAIN_ROWS
    metadata = dict(corpus=CORPUS, rule=rule, weights=WEIGHTS[rule], vocab_size=67)
    if seed is not None:
        metadata.update(split="train", seed=seed)
    else:
        metadata.update(split="eval", prompt_groups=list(SPLITS), group_sizes=[size // 2] * 2)
    writer = PackedSequenceWriter(directory, sequence_length=5, num_sequences=size,
                                  shard_sequences=size, metadata=metadata)
    for batch in batches:
        writer.write(batch)
    manifest = writer.finish()
    desc = json.loads(manifest.read_bytes())
    shard, = desc["shards"]
    shard["sha256"] = sha256(directory / shard["path"])
    manifest.write_text(json.dumps(desc, sort_keys=True, indent=2) + "\n")
    return manifest, shard


def construct(root):
    source = Path(__file__).parent
    record = json.loads((source / "construction.json").read_bytes())
    for relative, rule, seed in splits():
        dest = root / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "data"
            manifest, shard = write_split(stage, rule, seed)
            expected = record["shard_sha256"][f"{relative}/{shard['path']}"]
            if manifest.read_bytes() != (source / relative / "manifest.json").read_bytes() or expected != shard["sha256"]:
                raise ValueError(f"Rebuilt corpus differs from the committed record at {relative}")
            if dest.exists():
                if (dest / "manifest.json").read_bytes() != manifest.read_bytes() or sha256(dest / shard["path"]) != expected:
                    raise ValueError(f"Existing corpus differs from its reconstruction at {dest}")
            else:
                stage.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    construct(parser.parse_args().destination)
