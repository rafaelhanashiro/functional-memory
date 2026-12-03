import numpy as np

from scaffolds.transformer.data.corpora.two_query_games.build import (
    DRAW_TOKENS, ORDERS, RULES, population_rows, training_rows,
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
