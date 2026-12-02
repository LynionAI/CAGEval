"""Public scoring and grouping conventions."""

import unittest

import numpy as np

from cageval import fusion_gain, groupify


class TestFusionGain(unittest.TestCase):
    def test_stronger_branch_can_switch_between_properties(self):
        actual = fusion_gain([0.25, 0.10], [0.20, 0.12], [0.15, 0.30])
        np.testing.assert_allclose(actual, [0.05, -0.20])

    def test_rejects_accidental_broadcasting_across_properties(self):
        with self.assertRaises(ValueError):
            fusion_gain(np.ones((2, 1)), np.ones(2), np.ones(2))


class TestPublicGroups(unittest.TestCase):
    def test_unlabelled_concept_has_its_own_group(self):
        design = [[0, 0, 1], [0, 1, 0], [0, 0, 0], [0, 0, 1]]
        groups = groupify(design)
        self.assertEqual(groups[0], groups[3])
        self.assertEqual(len(set(groups)), 3)
