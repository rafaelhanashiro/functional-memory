"""Synthetic next-token lookup of values attached to unordered token pairs."""

import numpy as np


SYMBOL_COUNT = 16
VALUE_COUNT = 8
LOOKUP = SYMBOL_COUNT + VALUE_COUNT
ANSWER_CUE = LOOKUP + 1
VOCAB_SIZE = ANSWER_CUE + 1

VALUE_POSITIONS = (2, 5, 8, 11)
QUERY_FIRST = 13
QUERY_SECOND = 14
READOUT = 15


def _permutations(rng, size, count):
    indices = np.broadcast_to(np.arange(count, dtype=np.int32), (size, count))
    return rng.permuted(indices, axis=1)


def batch(rng: np.random.Generator, size: int, reverse_probability: float) -> dict:
    """Draw independent records, queries and answers. Target indexes a record slot."""
    if not 0 <= reverse_probability <= 1:
        raise ValueError("reverse_probability must lie in [0, 1]")
    rows = np.arange(size)
    # A rectangle uses each symbol twice, so neither query token identifies a record.
    symbols = _permutations(rng, size, SYMBOL_COUNT)[:, :4]
    edges = symbols[:, [[0, 2], [0, 3], [1, 2], [1, 3]]]
    pairs = edges[rows[:, None], _permutations(rng, size, 4)]
    flip_record = rng.random((size, 4, 1)) < 0.5
    pairs = np.where(flip_record, pairs[:, :, ::-1], pairs)
    values = SYMBOL_COUNT + _permutations(rng, size, VALUE_COUNT)[:, :4]

    target = rng.integers(4, size=size, dtype=np.int32)
    reverse = rng.random(size) < reverse_probability
    stored_pair = pairs[rows, target]

    tokens = np.empty((size, READOUT + 2), dtype=np.int32)
    records = tokens[:, :12].reshape(size, 4, 3)
    records[:, :, :2] = pairs
    records[:, :, 2] = values
    tokens[:, 12] = LOOKUP
    tokens[:, QUERY_FIRST:QUERY_SECOND + 1] = np.where(
        reverse[:, None], stored_pair[:, ::-1], stored_pair
    )
    tokens[:, READOUT] = ANSWER_CUE
    tokens[:, -1] = values[rows, target]
    return {"tokens": tokens, "target": target, "reversed": reverse}


def counterfactual_views(examples: dict) -> tuple[dict, dict]:
    """Return stored-order and reversed-order lookups with identical records/answers."""
    tokens = examples["tokens"]
    target = examples["target"]
    rows = np.arange(len(tokens))
    record_first = 3 * target
    ordered = tokens.copy()
    ordered[:, QUERY_FIRST] = tokens[rows, record_first]
    ordered[:, QUERY_SECOND] = tokens[rows, record_first + 1]
    reversed_tokens = ordered.copy()
    reversed_tokens[:, [QUERY_FIRST, QUERY_SECOND]] = ordered[:, [QUERY_SECOND, QUERY_FIRST]]
    return (
        {"tokens": ordered, "target": target, "reversed": np.zeros(len(tokens), dtype=bool)},
        {"tokens": reversed_tokens, "target": target, "reversed": np.ones(len(tokens), dtype=bool)},
    )
