import unittest

import numpy as np

from scaffolds.transformer.data.corpora.pair_lookup import task


class LookupTaskTests(unittest.TestCase):
    def test_records_and_targets(self):
        examples = task.batch(np.random.default_rng(41), 256, 0.5)
        tokens = examples['tokens']
        records = tokens[:, :12].reshape(-1, 4, 3)
        np.testing.assert_array_equal(tokens[:, task.VALUE_POSITIONS], records[:, :, 2])
        self.assertTrue((tokens[:, 12] == task.LOOKUP).all())
        self.assertTrue((tokens[:, task.READOUT] == task.ANSWER_CUE).all())
        self.assertTrue(np.all((tokens >= 0) & (tokens < task.VOCAB_SIZE)))
        for row, target, reverse, record in zip(tokens, examples['target'], examples['reversed'], records):
            pair = row[[task.QUERY_FIRST, task.QUERY_SECOND]]
            np.testing.assert_array_equal(pair, record[target, :2][::-1] if reverse else record[target, :2])
            self.assertEqual(row[-1], record[target, 2])
            self.assertEqual(len(set(record[:, 2])), 4)
            self.assertTrue((record[:, 2] >= task.SYMBOL_COUNT).all())
            self.assertTrue((record[:, :2] < task.SYMBOL_COUNT).all())
            self.assertEqual(len({frozenset(edge) for edge in record[:, :2]}), 4)
            _, counts = np.unique(record[:, :2], return_counts=True)
            np.testing.assert_array_equal(counts, [2, 2, 2, 2])

    def test_paired_views(self):
        for probability in (0, 0.5, 1):
            examples = task.batch(np.random.default_rng(17), 300, probability)
            original = examples['tokens'].copy()
            ordered, reversed_view = task.counterfactual_views(examples)
            self.assertFalse(ordered['reversed'].any())
            self.assertTrue(reversed_view['reversed'].all())
            self.assertGreater(len(np.unique(examples['target'])), 1)
            self.assertLess(abs(examples['reversed'].mean() - probability), 0.12)
            differences = np.flatnonzero((ordered['tokens'] != reversed_view['tokens']).any(axis=0))
            np.testing.assert_array_equal(differences, [task.QUERY_FIRST, task.QUERY_SECOND])
            np.testing.assert_array_equal(ordered['tokens'][:, task.QUERY_FIRST], reversed_view['tokens'][:, task.QUERY_SECOND])
            np.testing.assert_array_equal(ordered['tokens'][:, task.QUERY_SECOND], reversed_view['tokens'][:, task.QUERY_FIRST])
            np.testing.assert_array_equal(ordered['target'], reversed_view['target'])
            reconstructed = np.where(examples['reversed'][:, None], reversed_view['tokens'], ordered['tokens'])
            np.testing.assert_array_equal(original, reconstructed)
            np.testing.assert_array_equal(examples['tokens'], original)

    def test_reproducible_for_seed(self):
        first = task.batch(np.random.default_rng(3), 32, 0.5)
        repeat = task.batch(np.random.default_rng(3), 32, 0.5)
        for key in first:
            np.testing.assert_array_equal(first[key], repeat[key])
