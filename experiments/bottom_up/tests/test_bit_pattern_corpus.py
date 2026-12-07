from collections import Counter
from itertools import combinations, permutations

import numpy as np

from scaffolds.transformer.data.corpora.bit_pattern_games.build import (
    CORPUS, HELDOUT, RULES, answer_probabilities, evaluation_prompts, evaluation_rows,
    match_counts, sample_answers, training_batches, training_rows,
)


def test_balanced_heldout_pairs_and_complete_evaluation():
    assert CORPUS == "bit_pattern_games_v1"
    assert np.all(HELDOUT.sum(axis=0) == 4) and np.all(HELDOUT.sum(axis=1) == 4)
    matches = [4 - (int(q) ^ int(k)).bit_count() for q, k in zip(*np.where(HELDOUT), strict=True)]
    np.testing.assert_array_equal(np.bincount(matches, minlength=5), [4, 16, 24, 16, 4])
    seen = evaluation_prompts("seen")
    hold = evaluation_prompts("heldout")
    for prompts, heldout in ((seen, False), (hold, True)):
        assert prompts.shape == (2304, 4) and len(np.unique(prompts, axis=0)) == 2304
        assert np.all(HELDOUT[prompts[:, 3:4] - 48, prompts[:, :3] % 16] == heldout)
        assert (np.sort(prompts[:, :3] // 16, axis=1) == np.arange(3)).all()
    matched = match_counts(hold)
    assert np.sum(np.all(np.sort(matched, axis=1) == [0, 2, 4], axis=1)) == 72
    probs = answer_probabilities(hold, "extremes")
    assert np.sum(np.all(np.isclose(probs, 1/3), axis=1)) == 432
    for query in range(16):
        rows = hold[hold[:, 3] == 48 + query]
        triples = {tuple(sorted(map(int, keys))) for keys in rows[:, :3] % 16}
        assert triples == set(combinations(np.where(HELDOUT[query])[0], 3))
        for triple in triples:
            expected = {(a,b,c) for a,b,c in permutations(triple)}
            counts = Counter(tuple(keys) for keys in rows[:, :3] % 16 if tuple(sorted(keys)) == triple)
            assert set(counts) == expected and set(counts.values()) == {6}
    # The exact target distribution has the same frequency on both sides of the split.
    for rule in RULES:
        p_seen = answer_probabilities(seen, rule).round(12)
        p_hold = answer_probabilities(hold, rule).round(12)
        assert Counter(map(tuple, p_seen)) == Counter(map(tuple, p_hold))
        rows = evaluation_rows(rule)
        np.testing.assert_array_equal(rows[:, :4], np.concatenate([seen, hold]))


def test_answer_laws_and_color_indices():
    # Order green(complement), red(exact match), blue(two matches); all 4-bit keys.
    rows = np.array([[32 + 5, 10, 16 + 9, 48 + 10]], dtype=np.uint16)
    np.testing.assert_array_equal(match_counts(rows), [[0, 4, 2]])
    np.testing.assert_allclose(answer_probabilities(rows, "extremes"), [[9/19, 1/19, 9/19]])
    np.testing.assert_allclose(answer_probabilities(rows, "monotone"), [[9/13, 3/13, 1/13]])
    trial = np.repeat(rows, 3, axis=0)
    np.testing.assert_array_equal(sample_answers(trial, "extremes", np.array([.10, .50, .95]))[:, 4],
                                  [64, 65, 66])


def test_paired_sampling_prefix_and_train_pair_coverage():
    seen = training_rows(2, 64000, "extremes")
    control = training_rows(2, 64000, "monotone")
    np.testing.assert_array_equal(seen[:, :4], control[:, :4])
    assert ((seen[:, 4] != control[:, 4]).mean() > .1)
    assert not np.array_equal(seen[:100], training_rows(1, 100, "extremes"))
    np.testing.assert_array_equal(seen[:501], np.concatenate(list(training_batches(2, 501, "extremes", chunk_size=29))))
    queries, records = seen[:, 3] - 48, seen[:, :3]
    keys = records % 16
    assert (np.sort(records // 16, axis=1) == np.arange(3)).all()
    assert (np.diff(np.sort(keys, axis=1), axis=1) > 0).all()
    support = np.zeros_like(HELDOUT)
    support[queries[:, None], keys] = True
    np.testing.assert_array_equal(support, ~HELDOUT)
    for rows, rule in [(seen, "extremes"), (control, "monotone")]:
        probs = answer_probabilities(rows[:, :4], rule)
        onehot = np.eye(3)[rows[:, 4] - 64]
        bins = np.floor(probs * 10).astype(int)
        for group in np.unique(bins):
            member = (bins == group)
            if member.sum() > 500:
                assert abs(onehot[member].mean() - probs[member].mean()) < .025
