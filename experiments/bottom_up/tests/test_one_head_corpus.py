import numpy as np
import pytest

from experiments.bottom_up.fixed_scores import sample_stream
from scaffolds.transformer.data.corpora.one_head_games.build import (
    ORDERS, WEIGHTS, population_rows, training_rows, verify_prefix, write_split,
)


@pytest.mark.parametrize("rule", WEIGHTS)
def test_training_stream_matches_fixed_score_game_and_exact_evaluation(rule):
    rows = training_rows(rule, 2, 4096)
    expected, _ = sample_stream(rule, 2, len(rows))
    np.testing.assert_array_equal(rows[:, [0, 1, 2, 4]], expected)
    assert np.all(rows[:, 3] == 3)
    population = population_rows(rule)
    for order in ORDERS:
        labels = population[(population[:, :3] == order).all(axis=1), -1]
        np.testing.assert_array_equal(np.bincount(labels, minlength=3)[order], WEIGHTS[rule])


def test_extended_stream_verifies_actual_prefix_rows(tmp_path):
    original = training_rows("independent", 1, 257)
    extended = training_rows("independent", 1, 769)
    source = tmp_path / "train"
    write_split(source, original, split="train", rule="independent", seed=1)
    pinned = tmp_path / "pinned.json"
    pinned.write_bytes((source / "manifest.json").read_bytes())
    verify_prefix(source, pinned, extended)
    # A changed last row in the original shard must fail even with its original manifest.
    disk = np.load(source / "shard-00000.npy", mmap_mode="r+")
    disk[-1, 4] = (disk[-1, 4] + 1) % 3
    disk.flush()
    with pytest.raises(ValueError, match="original training rows"):
        verify_prefix(source, pinned, extended)
