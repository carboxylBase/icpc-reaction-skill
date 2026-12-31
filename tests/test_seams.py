"""Check offline seam search without media files, models or a GPU."""

import itertools
import unittest

import numpy as np

from shortcast.planning import windows
from shortcast.seams import motion_windows


def cuts(plan):
    return tuple(s + overlap for s, _, overlap in plan[1:])


class SeamTests(unittest.TestCase):
    def test_all_long_lengths(self):
        rng = np.random.default_rng(1)
        for n in range(151, 902):
            baseline = windows(n, long_video=True)
            self.assertEqual(motion_windows(n, [1] * (n - 1)), baseline)
            motion = rng.random(n - 1)
            for extra in (False, True):
                plan = motion_windows(n, motion, extra_window=extra)
                self.assertEqual(len(plan), len(baseline) + int(extra))
                output = []
                for i, (s, length, history) in enumerate(plan):
                    self.assertEqual(history, 5 if i else 0)
                    self.assertEqual(s + history, len(output))
                    self.assertIn(length, range(41, 82, 4))
                    self.assertLess(s + history, n)
                    output.extend(range(s + history, min(s + length, n)))
                self.assertEqual(output, list(range(n)))
                self.assertIn(plan[-1][0] + plan[-1][1] - n, range(4))

    def test_optimum_matches_exhaustive_search(self):
        # Six windows cover 461 frames at most. Each cut can shift at most
        # eight frames earlier, but the shifts cannot be chosen independently.
        original = cuts(windows(450, long_video=True))
        candidates = [
            tuple(c - delta for c, delta in zip(original, shifts))
            for shifts in itertools.combinations_with_replacement([0, 4, 8], len(original))
        ]
        rng = np.random.default_rng(2)
        for _ in range(20):
            motion = rng.integers(0, 100, 449)

            def rank(seq, values=motion):
                # Multiply by 14 to compare on integer values.
                cost = sum(7 * values[c - 1] + sum(values[c - 5 : c + 2]) for c in seq)
                return cost, sum(original) - sum(seq), seq

            plan = motion_windows(450, motion)
            self.assertEqual(cuts(plan), min(candidates, key=rank))
            self.assertEqual(plan, motion_windows(450, motion.tolist()))

    def test_local_motion_avoids_a_still_pair_inside_a_gesture(self):
        motion = [1] * 152
        motion[76] = 0
        self.assertEqual(cuts(motion_windows(153, motion)), (77,))
        motion[72] = 100
        self.assertEqual(cuts(motion_windows(153, motion)), (81,))

    def test_protected_half_open_history_and_new_frames(self):
        # At 157 frames only F81 can join two windows, with support [76, 84).
        motion = [0] * 156
        clear = [(0, 76), (84, 157)]
        self.assertEqual(cuts(motion_windows(157, motion, protected=clear)), (81,))
        for span in ((76, 77), (80, 81), (81, 82), (83, 84)):
            with self.assertRaisesRegex(ValueError, "No feasible"):
                motion_windows(157, motion, protected=[span])
            plan = motion_windows(157, motion, protected=[span], extra_window=True)
            self.assertEqual(len(plan), 3)
            for c in cuts(plan):
                self.assertTrue(c + 3 <= span[0] or c - 5 >= span[1])
        with self.assertRaisesRegex(ValueError, "No feasible"):
            motion_windows(157, motion, protected=[(0, 157)], extra_window=True)

    def test_hand_occlusion_constrains_following_cuts(self):
        spans = [(92, 132), (228, 240), (410, 426)]
        plan = motion_windows(450, np.zeros(449), protected=spans)
        self.assertEqual(cuts(plan), (81, 157, 225, 301, 377))
        self.assertEqual(cuts(windows(450, long_video=True)), (81, 157, 233, 309, 385))

    def test_invalid_inputs(self):
        for n in (150, 902, 151.0):
            with self.assertRaises(ValueError):
                motion_windows(n, [0] * 150)
        for bad in (np.nan, np.inf, -1):
            with self.assertRaises(ValueError):
                motion_windows(151, [bad] + [0] * 149)
        for motion in ([0] * 149, [0] * 151, np.zeros((150, 1))):
            with self.assertRaises(ValueError):
                motion_windows(151, motion)
        for span in ((-1, 1), (0, 152), (1, 1), (0, 0.5), (True, 3)):
            with self.assertRaises(ValueError):
                motion_windows(151, [0] * 150, protected=[span])
        with self.assertRaises(ValueError):
            motion_windows(151, [0] * 150, extra_window=1)


if __name__ == "__main__":
    unittest.main()
