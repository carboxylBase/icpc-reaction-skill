import unittest

import numpy as np

from shortcast.entry_support import propose_support


def clip():
    seq = np.full((14, 100, 200, 3), 255, np.uint8)
    seq[1:, :26, :40] = [0, 0, 255]
    seq[1:, 26:65, :6] = [0, 0, 255]
    seq[8:, 26:65, :31] = [0, 0, 255]
    seq[:, 48:60, 10:12] = [255, 0, 0]
    return seq


class SupportTests(unittest.TestCase):
    def test_protected_occluder_and_mirror(self):
        seq = clip()
        copy = seq.copy()
        result, evidence = propose_support(seq, slot="red")
        self.assertEqual(evidence[0]["span"], [1, 8])
        self.assertEqual(evidence[0]["anchors"], [8, 9, 10])
        self.assertTrue(np.array_equal(seq, copy))
        self.assertTrue(np.array_equal(result[:, 48:60, 10:], seq[:, 48:60, 10:]))
        self.assertTrue(np.array_equal(result[:, :20], seq[:, :20]))
        self.assertTrue(np.array_equal(result[[0, 13]], seq[[0, 13]]))
        self.assertTrue(np.any(result[4, 41] != seq[4, 41]))
        mirrored, _ = propose_support(seq[:, :, ::-1], side="right", slot="red")
        np.testing.assert_array_equal(mirrored, result[:, :, ::-1])

    def test_no_sustained_future_or_gap(self):
        seq = clip()
        seq[8] = 255
        for data in [seq, seq[:7], clip()[:10]]:
            result, evidence = propose_support(data, slot="red")
            self.assertEqual(evidence, [])
            np.testing.assert_array_equal(result, data)

    def test_rejects_too_large_or_invalid_proposals(self):
        with self.assertRaises(ValueError):
            propose_support(clip(), slot="red", max_extra=0.4)
        with self.assertRaises(ValueError):
            propose_support(clip(), slot="unknown")
