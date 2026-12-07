import numpy as np
import pytest

from scaffolds.transformer.data.corpora.two_query_games.build import (
    DRAW_TOKENS, ORDERS, RULES, population_rows, training_rows, verify_prefix, write_split,
)


def test_population_weights_queries_and_orders_equally():
    rows = population_rows()
    assert rows.shape == (12 * 247, 5)
    for rule, counts in zip(RULES, ((13, 117, 117), (19, 57, 171)), strict=True):
        for order in ORDERS:
            match = (rows[:, :3] == order).all(axis=1) & (rows[:, 3] == DRAW_TOKENS[rule])
            np.testing.assert_array_equal(np.bincount(rows[match, 4], minlength=3)[order], counts)


def test_paired_stream_is_reproducible_and_obeys_both_query_laws():
    rows = training_rows(0, 96_000)
    np.testing.assert_array_equal(training_rows(0, 257), rows[:257])
    assert not np.array_equal(training_rows(1, 257), rows[:257])
    np.testing.assert_array_equal(np.sort(rows[:, :3], axis=1), np.tile(np.arange(3), (len(rows), 1)))
    assert set(rows[:, 3]) == {3, 4}
    for rule, weights in zip(RULES, ((1, 9, 9), (1, 3, 9)), strict=True):
        for order in ORDERS:
            match = (rows[:, :3] == order).all(axis=1) & (rows[:, 3] == DRAW_TOKENS[rule])
            trial_count = match.sum()
            assert abs(trial_count / len(rows) - 1 / 12) < 0.005
            observed = np.bincount(rows[match, 4], minlength=3)[order]
            np.testing.assert_allclose(observed / trial_count, np.array(weights) / sum(weights), atol=0.025)


@pytest.mark.parametrize("seed", [1, 2])
def test_longer_stream_checks_entire_original_prefix(tmp_path, seed):
    original = tmp_path / "train"
    manifest = write_split(original, training_rows(seed, 1024), "train", seed)
    pinned = tmp_path / "reference.json"
    pinned.write_bytes(manifest.read_bytes())
    extended = training_rows(seed, 2048)
    verify_prefix(original, pinned, extended)
    extended[1023, 3] = 7 - extended[1023, 3]  # Switch only the last original query.
    with pytest.raises(ValueError, match="differs from the original"):
        verify_prefix(original, pinned, extended)
