import unittest

import numpy as np

from shortcast.shoulder import propose_drive

TARGET = (0, 0, 255)
OTHER = (255, 0, 0)
SLEEVE = (97, 152, 81)


def entry():
    """One absent frame, seven narrow frames and exactly three wider views."""
    labels = np.full((11, 100, 200, 3), 255, dtype=np.uint8)
    labels[1:, :26, :24] = TARGET
    labels[1:8, 26:65, :5] = TARGET
    labels[8:, 26:72, :15] = TARGET
    # A second actor blocks part of the proposed expansion but not the donor.
    labels[:8, 46:59, 10:13] = OTHER
    drive = np.empty((11, 200, 400, 3), dtype=np.uint8)
    drive[:] = np.arange(len(drive), dtype=np.uint8)[:, None, None, None]
    drive[9, 78:138, :30] = SLEEVE
    return drive, labels


class ShoulderTests(unittest.TestCase):
    def assert_no_change(self, drive, labels, **kwargs):
        before_drive, before_labels = drive.copy(), labels.copy()
        result, ids, evidence = propose_drive(drive, labels, **{"slot": "red", **kwargs})
        self.assertIsNone(evidence)
        self.assertFalse(np.shares_memory(drive, result))
        self.assertFalse(np.shares_memory(labels, ids))
        np.testing.assert_array_equal(result, before_drive)
        np.testing.assert_array_equal(ids, before_labels)
        np.testing.assert_array_equal(drive, before_drive)
        np.testing.assert_array_equal(labels, before_labels)

    def test_only_new_background_uses_the_middle_donor_shoulder(self):
        drive, labels = entry()
        before_drive, before_labels = drive.copy(), labels.copy()
        result, ids, evidence = propose_drive(drive, labels, slot="red")
        self.assertFalse(np.shares_memory(drive, result))
        self.assertFalse(np.shares_memory(labels, ids))
        np.testing.assert_array_equal(drive, before_drive)
        np.testing.assert_array_equal(labels, before_labels)
        self.assertEqual(evidence["span"], [1, 8])
        self.assertEqual(evidence["anchors"], [8, 9, 10])
        self.assertEqual(evidence["donor"], 9)
        self.assertEqual((result.dtype, ids.dtype), (np.uint8, np.uint8))
        added = np.any(ids != labels, axis=3)
        self.assertTrue(added.any())
        self.assertTrue(np.all(labels[added] == 255))
        self.assertTrue(np.all(ids[added] == TARGET))
        self.assertFalse(added[:, :26].any())
        self.assertTrue(added[4, 50, 9])
        self.assertFalse(added[:8, 46:59, 10:].any())
        pixels = added.repeat(2, axis=1).repeat(2, axis=2)
        np.testing.assert_array_equal(np.any(result != drive, axis=3), pixels)
        self.assertTrue(np.all(result[pixels] == SLEEVE))
        counts = {i: int(mask.sum()) for i, mask in enumerate(pixels) if mask.any()}
        self.assertEqual({int(i): n for i, n in evidence["counts"].items()}, counts)

    def test_one_frame_delay_then_width_and_height_sweep(self):
        drive, labels = entry()
        _, ids, _ = propose_drive(drive, labels, slot="red")
        added = np.any(ids != labels, axis=3)
        self.assertFalse(added[:2].any())
        self.assertFalse(added[9:].any())
        # At 40% height the width is ceil(15 * 1.4 * .91) = 20.
        # Five columns already belong to the actor. The first step reaches ten.
        np.testing.assert_array_equal(np.flatnonzero(added[2, 40]), np.arange(5, 10))
        np.testing.assert_array_equal(np.flatnonzero(added[3, 40]), np.arange(5, 20))
        self.assertTrue(added[2, 44].any())
        self.assertFalse(added[2, 45:].any())
        self.assertTrue(added[3, 63].any())
        self.assertFalse(added[3, 64:].any())
        self.assertTrue(added[4, 64].any())

    def test_half_width_onset_clips_the_same_donor_texture(self):
        drive, labels = entry()
        # Encode donor coordinates so changing the sampling scale is visible.
        drive[9, :, :30, 0] = np.arange(30)
        drive[9, :, :30, 1] = np.arange(200)[:, None]
        result, _, _ = propose_drive(drive, labels, slot="red")
        # Both frames have the same full support at y=80. The eroded donor
        # spans x=0..27. GROW samples the entire width before clipping onset.
        self.assertTrue(np.all(result[3, 80, 10:40, 1] == 89))
        self.assertEqual(result[3, 80, 39, 0], 27)
        expected = [7, 8, 9, 9, 10, 11, 12, 12, 13, 14]
        np.testing.assert_array_equal(result[3, 80, 10:20, 0], expected)
        np.testing.assert_array_equal(result[2, 80, 10:20], result[3, 80, 10:20])
        np.testing.assert_array_equal(result[2, 80, 20:40], drive[2, 80, 20:40])

    def test_right_entry_is_mirrored_and_slot_is_selectable(self):
        drive, labels = entry()
        result, ids, evidence = propose_drive(drive, labels, slot="red")
        mirror, mirrored_ids, mirrored_evidence = propose_drive(
            drive[:, :, ::-1], labels[:, :, ::-1], slot="red", side="right"
        )
        np.testing.assert_array_equal(mirror, result[:, :, ::-1])
        np.testing.assert_array_equal(mirrored_ids, ids[:, :, ::-1])
        self.assertEqual(mirrored_evidence, evidence)
        # Swap red and green in the ID map only. BGR donor texture stays unchanged.
        swapped = [0, 2, 1]
        green_drive, green_ids, green_evidence = propose_drive(
            drive, labels[..., swapped], slot="green"
        )
        np.testing.assert_array_equal(green_drive, result)
        np.testing.assert_array_equal(green_ids, ids[..., swapped])
        self.assertEqual(green_evidence["counts"], evidence["counts"])

    def test_natural_gain_is_narrower_and_mirrors(self):
        drive, labels = entry()
        _, base, _ = propose_drive(drive, labels, slot="red")
        _, natural, info = propose_drive(drive, labels, slot="red", gain=1.0)
        self.assertEqual(info["gain"], 1.0)
        self.assertLess(np.sum(natural != labels), np.sum(base != labels))
        _, mirrored, _ = propose_drive(
            drive[:, :, ::-1], labels[:, :, ::-1], slot="red", side="right", gain=1.0
        )
        np.testing.assert_array_equal(mirrored, natural[:, :, ::-1])
        for gain in (0, 1.2, 2, True, float("nan")):
            with self.assertRaises(ValueError):
                propose_drive(drive, labels, slot="red", gain=gain)

    def test_missing_entry_or_insufficient_future(self):
        drive, labels = entry()
        self.assert_no_change(drive[1:], labels[1:])
        self.assert_no_change(drive[:8], labels[:8])
        self.assert_no_change(drive[:10], labels[:10])
        self.assert_no_change(drive, labels, slot="green")
        self.assert_no_change(drive, labels, side="right")
        self.assert_no_change(drive, np.full_like(labels, 255))

    def test_disappearance_before_three_valid_anchors(self):
        drive, labels = entry()
        # Even with three complete anchors after the gap, do not cross it.
        labels[7] = 255
        self.assert_no_change(drive, labels)

    def test_disconnected_proposals_below_occluder_are_discarded(self):
        drive, labels = entry()
        # The last three frames still contain a valid donor. Only F8 may change.
        labels[1:8, 26:30, :30] = OTHER
        _, ids, evidence = propose_drive(drive, labels, slot="red")
        np.testing.assert_array_equal(labels[:8], ids[:8])
        self.assertEqual(list(evidence["counts"]), ["8"])

    def test_disconnected_future_shoulder_is_not_evidence(self):
        for anchor in (8, 9, 10):
            with self.subTest(frame=anchor):
                drive, labels = entry()
                labels[anchor, 26:35, :35] = OTHER
                self.assert_no_change(drive, labels)

    def test_noise_under_occluder_cannot_seed_a_second_head(self):
        drive, labels = entry()
        labels[1:8, 14:18, :35] = OTHER
        labels[1:8, 18:26, :35] = 255
        labels[1:8, 18:20, :1] = TARGET
        _, ids, evidence = propose_drive(drive, labels, slot="red")
        np.testing.assert_array_equal(labels[:8], ids[:8])
        self.assertEqual(list(evidence["counts"]), ["8"])

    def test_broad_outline_without_a_usable_donor_core(self):
        drive, labels = entry()
        # The head and shoulder stay connected. No donor rows in the sampling
        # band have a contiguous patch extending from the edge.
        labels[9, 37:72, :2] = 255
        self.assert_no_change(drive, labels)

    def test_non_palette_label_is_rejected(self):
        drive, labels = entry()
        for color in ((0, 0, 254), (255, 0, 255), (0, 0, 0)):
            with self.subTest(color=color), self.assertRaises(ValueError):
                labels[0, 90, 185] = color
                propose_drive(drive, labels, slot="red")

    def test_rejects_invalid_shapes_dtypes_and_edge_options(self):
        drive, labels = entry()
        many_drive = np.zeros((82, 32, 32, 3), np.uint8)
        many_labels = np.full((82, 16, 16, 3), 255, np.uint8)
        for case, video, ids in (
            ("empty", drive[:0], labels[:0]),
            ("too long", many_drive, many_labels),
            ("small label height", drive[:, :30], labels[:, :15]),
            ("duration", drive[:-1], labels),
            ("width", drive[:, :, :-1], labels),
            ("height", drive, labels[:, :-1]),
            ("drive rank", drive[0], labels),
            ("label rank", drive, labels[0]),
            ("drive channels", drive[..., :2], labels),
            ("label channels", drive, labels[..., :2]),
            ("float drive", drive.astype(np.float32), labels),
            ("signed labels", drive, labels.astype(np.int16)),
        ):
            with self.subTest(case=case), self.assertRaises(ValueError):
                propose_drive(video, ids, slot="red")
        with self.assertRaises(ValueError):
            propose_drive(drive, labels, slot="unknown")
        with self.assertRaises(ValueError):
            propose_drive(drive, labels, slot="red", side="top")
