import numpy as np

from results.exploratory.pair_lookup.probe import score_statistics, summarize


def test_score_alignment():
    a = np.array([1.0, -3.0])
    assert score_statistics(a, -a)["signed_alignment"] == -1
    assert score_statistics(a, a)["signed_alignment"] == 1
    assert score_statistics(a, -a)["flip_fraction"] == 1
    assert score_statistics(0 * a, 0 * a)["signed_alignment"] is None


def test_paired_heads_and_target_positions():
    slots = np.array([3, 0])
    weights = np.array([[0.1, 0.05, 0.05, 0.8], [0.3, 0.3, 0.2, 0.2]])[:, None, None, :]
    scores = np.ones_like(weights)
    ordered = dict(prediction=np.array([16, 16]), correct=np.array([1, 0], dtype=bool), nll=np.ones(2), weights=weights, scores=scores,
                   within=np.ones((2, 1, 1)))
    reversed_ = {**ordered, "correct": np.array([1, 1], dtype=bool), "scores": -scores}
    result = summarize(ordered, reversed_, slots)
    head, = result["heads"]
    assert result["ordered"]["answer_accuracy"] == result["both_correct_fraction"] == 0.5
    assert result["reversed"]["answer_accuracy"] == 1.0
    assert result["ordered"]["prediction_counts"][16] == sum(result["ordered"]["prediction_counts"]) == 2
    assert head["target_value"]["signed_alignment"] == -1.0
    assert head["within_pair"]["signed_alignment"] == 1.0
    assert head["ordered_target_weight"] == 0.55
    assert head["both_target_preference"] == head["flip_and_both_target_preference"] == 0.5
