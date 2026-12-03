from copy import deepcopy

import pytest

from scaffolds.transformer.data.packed import verify_appended_shards


def test_appended_training_requires_exact_checksummed_prefix():
    parent = dict(format="ofm-packed-sequences", version=1, dtype="uint16", sequence_length=65,
                  num_sequences=3, shards=[dict(sha256="1"*64, sequence_start=0, num_sequences=3)])
    extended = deepcopy(parent)
    extended["shards"].append(dict(sha256="2"*64, sequence_start=3, num_sequences=5))
    extended["num_sequences"] += 5
    verify_appended_shards(parent, extended)
    with pytest.raises(ValueError):
        verify_appended_shards(parent, parent)
    for field, value in (("sha256", "3"*64), ("sha256", None), ("sequence_start", 1), ("num_sequences", 2)):
        bad = deepcopy(extended)
        bad["shards"][0][field] = value
        with pytest.raises(ValueError):
            verify_appended_shards(parent, bad)
