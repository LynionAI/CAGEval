"""Regression checks for disjoint split-halves and singleton category groups."""

import unittest

import numpy as np
from scipy.stats import spearmanr

from things_eeg_controls import groupify, partition, reliability_ceiling, spearman_brown


class ControlConventions(unittest.TestCase):
    def test_unlabelled_concepts_form_distinct_groups(self):
        categories = np.array([[0, 1, 0, 0], [0, 0, 0, 1],
                               [0, 0, 0, 0], [0, 0, 0, 0]])
        np.testing.assert_array_equal(groupify(categories), [1, 3, 2, 3])
        np.testing.assert_array_equal(groupify(categories, legacy_label_offset=True), [1, 3, 2, 3])
        groups = groupify(categories, legacy_label_offset=False)
        self.assertEqual(len(set(groups)), len(categories))
        for train, test in partition(groups, n_folds=2):
            self.assertFalse(set(groups[train]).intersection(groups[test]))

    def test_split_half_permutations(self):
        # One permutation determines both halves for each concept.
        ratings = np.array([[1, 7, 2, 15], [5, 4, 3, 1], [0, 2, 6, 11],
                            [5, 16, 8, 1], [9, 0, 2, 8], [2, 1, 8, 1]])
        groups = np.arange(len(ratings))
        ids = np.repeat(groups, ratings.shape[1])
        rng = np.random.default_rng(17)
        first = [rng.permutation(4) for _ in groups]
        half = np.array([row[order[:2]].mean() for row, order in zip(ratings, first)])
        for legacy in (False, True):
            second = [rng.permutation(4) for _ in groups] if legacy else first
            other = [row[order[2:]].mean() for row, order in zip(ratings, second)]
            expected = spearman_brown(spearmanr(half, other).statistic)
            actual, _ = reliability_ceiling(ratings.ravel(), ids, n_draw=1, seed=17,
                                            legacy_overlapping_halves=legacy)
            self.assertAlmostEqual(actual, expected)
            if legacy:
                default, _ = reliability_ceiling(ratings.ravel(), ids, n_draw=1, seed=17)
                self.assertAlmostEqual(default, expected)


if __name__ == "__main__":
    unittest.main()
