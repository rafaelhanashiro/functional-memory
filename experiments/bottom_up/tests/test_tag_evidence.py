from itertools import permutations

import numpy as np
import pytest

from scaffolds.transformer.data.corpora.tag_evidence import task


def test_disjoint_bindings_and_matched_heldout_queries():
    splits = [task.assignments(split) for split in ("train", "eval", "heldout")]
    assert [len(split) for split in splits] == [9504, 1188, 1188]
    np.testing.assert_array_equal(
        np.unique(np.concatenate(splits), axis=0), list(permutations(range(4, 16), 4))
    )
    heldout = task.heldout_prefixes(size=500).reshape(500, 3, 9)
    assert np.all(heldout[:, :1, :8] == heldout[:, :, :8])
    assert np.all(heldout[:, :, -1] == [16, 17, 18])
    records = heldout[:, 0, :8]
    assert len(np.unique(records, axis=0)) == len(records)
    tags, colors = records[:, ::2], records[:, 1::2]
    assert np.all(np.sort(tags, axis=1) == np.arange(4))
    bindings = np.take_along_axis(colors, np.argsort(tags, axis=1), axis=1)
    assert set(map(tuple, bindings)) <= set(map(tuple, splits[-1]))


@pytest.mark.parametrize(("rule", "weights"), [
    ("redundant", [[1, 9, 1, 9], [1, 1, 9, 9], [1, 9, 9, 9]]),
    ("independent", [[1, 3, 1, 3], [1, 1, 3, 3], [1, 3, 3, 9]]),
])
def test_exact_sampling_law(rule, weights):
    tokens = task.batch(np.random.default_rng(7), 90_000, "eval", rule)
    tags, colors = tokens[:, :8:2], tokens[:, 1:8:2]
    sampled = colors == tokens[:, -1:]
    assert np.all(sampled.sum(axis=1) == 1)
    sampled_tag = tags[sampled]
    weights = np.asarray(weights)
    expected = weights / weights.sum(axis=1, keepdims=True)
    query = tokens[:, -2] - 16
    np.testing.assert_allclose(task.record_probabilities(tokens[:, :-1], rule), expected[query[:, None], tags])
    for q in range(3):
        counts = np.bincount(sampled_tag[query == q], minlength=4)
        np.testing.assert_allclose(counts / counts.sum(), expected[q], atol=0.012)


def test_rules_share_records_queries_and_random_answer_draws():
    redundant, independent = (
        task.batch(np.random.default_rng(322), 4_096, "train", rule)
        for rule in ("redundant", "independent")
    )
    np.testing.assert_array_equal(redundant[:, :-1], independent[:, :-1])
    assert np.any(redundant[:, -1] != independent[:, -1])
