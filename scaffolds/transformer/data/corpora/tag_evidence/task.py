"""Token sequences for learning how overlapping tags affect evidence."""

from functools import cache
from itertools import permutations

import numpy as np


VOCAB_SIZE = 19
VALUE_POSITIONS = (1, 3, 5, 7)
READOUT = 8
PARTITION_SEED = 149
WEIGHTS = {"redundant": [1, 9, 9], "independent": [1, 3, 9]}
# Indexed by the bitwise intersection of record and query tags (none, A, B, AB).
MATCH_COUNTS = np.array([0, 1, 1, 2])
PRESENTATIONS = np.array(list(permutations(range(4))), dtype=np.int32)


@cache
def assignments(split):
    """Partition the tag-to-color bindings independently of record order or query."""
    bindings = np.array(list(permutations(range(4, 16), 4)), dtype=np.int32)
    np.random.default_rng(PARTITION_SEED).shuffle(bindings, axis=0)
    train, validation, heldout = np.split(bindings, [9_504, 10_692])
    table = {"train": train, "eval": validation, "heldout": heldout}[split]
    table.setflags(write=False)
    return table


def record_probabilities(prefixes, rule):
    """Exact answer distribution over the four displayed records, in sequence order."""
    tags = prefixes[:, :READOUT:2]
    query_bits = prefixes[:, READOUT:READOUT + 1] - 15
    matches = MATCH_COUNTS[tags & query_bits]
    weights = np.asarray(WEIGHTS[rule])[matches]
    return weights / weights.sum(axis=1, keepdims=True)


def _records(bindings, order):
    records = np.empty((len(bindings), READOUT), dtype=np.int32)
    records[:, ::2] = order
    records[:, 1::2] = np.take_along_axis(bindings, order, axis=1)
    return records


def batch(rng, size, split, rule):
    """Draw training or validation episodes. The two rules use identical RNG draws."""
    table = assignments(split)
    bindings = table[rng.integers(len(table), size=size)]
    order = PRESENTATIONS[rng.integers(len(PRESENTATIONS), size=size)]
    tokens = np.empty((size, READOUT + 2), dtype=np.int32)
    tokens[:, :READOUT] = _records(bindings, order)
    tokens[:, READOUT] = rng.integers(16, VOCAB_SIZE, size=size)
    cdf = np.cumsum(record_probabilities(tokens[:, :-1], rule), axis=1)
    target_slot = (rng.random((size, 1)) >= cdf[:, :-1]).sum(axis=1)
    tokens[:, -1] = tokens[np.arange(size), 2 * target_slot + 1]
    return tokens


def heldout_prefixes(seed=641027, size=4096):
    """Draw distinct held-out record presentations, each queried for A, B and AB."""
    table = assignments("heldout")
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(table) * len(PRESENTATIONS), size=size, replace=False)
    binding, ordering = np.divmod(ids, len(PRESENTATIONS))
    records = _records(table[binding], PRESENTATIONS[ordering])
    prefixes = np.empty((size, 3, READOUT + 1), dtype=np.int32)
    prefixes[:, :, :READOUT] = records[:, None, :]
    prefixes[:, :, READOUT] = [16, 17, 18]
    return prefixes.reshape(-1, READOUT + 1)
