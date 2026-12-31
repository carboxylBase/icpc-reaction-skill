import unittest

import numpy as np

from shortcast.history_probe import gold_history_mask


class HistoryProbeTests(unittest.TestCase):
    def setUp(self):
        self.plate = np.full((40, 48, 3), 170, np.uint8)
        self.frame = self.plate.copy()
        self.allowed = np.zeros((40, 48), bool)
        self.allowed[5:26, 6:30] = True

    def test_gold_residual_respects_fingers_and_approved_region(self):
        self.frame[6:22, 4:33] = (50, 194, 217)
        self.frame[16:20, 17:21] = (30, 98, 125)
        before = self.frame.copy()
        mask = gold_history_mask(self.frame, self.plate, self.allowed)
        self.assertEqual(mask[11, 12], 255)
        self.assertFalse(mask[16:20, 17:21].any())
        self.assertFalse(mask[~self.allowed].any())
        np.testing.assert_array_equal(before, self.frame)

    def test_ignore_persistent_gold_and_isolated_noise(self):
        self.frame[6:12, 6:16] = (14, 160, 202)
        self.plate[6:12, 6:16] = (12, 161, 210)
        self.frame[22, 25] = (0, 170, 210)
        self.assertFalse(gold_history_mask(self.frame, self.plate, self.allowed).any())

    def test_reject_misaligned_plate_or_non_boolean_region(self):
        with self.assertRaises(ValueError):
            gold_history_mask(self.frame, self.plate[1:], self.allowed)
        with self.assertRaises(ValueError):
            gold_history_mask(self.frame, self.plate, self.allowed.astype(np.uint8))
