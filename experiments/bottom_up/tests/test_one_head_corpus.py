import numpy as np
import pytest

from experiments.bottom_up.fixed_scores import sample_stream
from scaffolds.transformer.data.corpora.one_head_games.build import ORDERS, WEIGHTS, population_rows, training_rows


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
