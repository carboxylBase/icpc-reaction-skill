import unittest

import numpy as np

from shortcast.edge_review import edge_profile, edge_summary, review_edge


def silhouette(width):
    m = np.zeros((100, 200), dtype=bool)
    m[:23, :60] = True
    m[23:65, :width] = True
    return m


class EdgeReviewTests(unittest.TestCase):
    def test_ignore_isolated_background_object_and_mirror(self):
        mask = silhouette(12)
        mask[29:61, 23:130] = True
        left = edge_profile(mask)
        self.assertAlmostEqual(left["ratio"], 0.2)
        self.assertEqual(left, edge_profile(mask[:, ::-1], side="right"))
        self.assertIsNone(edge_profile(mask, side="right")["ratio"])

    def test_review_requires_sustained_visible_head(self):
        profiles = [edge_profile(silhouette(w)) for w in [0, 0, 40, 4, 3, 2, 45, 0, 4, 1]]
        self.assertEqual(review_edge(profiles, offset=18), [[21, 24], [25, 28]])
        self.assertEqual(review_edge(profiles, min_head=0.31), [])
        self.assertEqual(review_edge([]), [])

    def test_subject_nowhere_near_edge(self):
        mask = np.roll(silhouette(15), 20, axis=1)
        self.assertEqual(review_edge([edge_profile(mask)] * 5), [])

    def test_missing_head_is_inconclusive_even_without_a_warning(self):
        missing = edge_profile(np.zeros_like(silhouette(0)))
        partial = edge_profile(silhouette(4))
        normal = edge_profile(silhouette(45))
        summary = edge_summary([missing, missing, partial, normal, missing], offset=129)
        self.assertEqual(summary["review"], [])
        self.assertEqual(summary["head_unmeasurable"], [[129, 131], [133, 134]])
        self.assertEqual(summary["measurable_frames"], 2)
        self.assertEqual(summary["narrow_all"], [[131, 132]])
        summary = edge_summary([missing] * 10)
        self.assertEqual(summary["measurable_frames"], 0)
        self.assertEqual(summary["head_unmeasurable"], [[0, 10]])
        self.assertEqual(edge_summary([partial] * 3, offset=133)["review"], [[133, 136]])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            edge_profile(np.zeros((60, 80, 3)))
        with self.assertRaises(ValueError):
            edge_profile(silhouette(21), shoulder=(0.1, 0.4))
        with self.assertRaises(ValueError):
            review_edge([], persistence=0)
