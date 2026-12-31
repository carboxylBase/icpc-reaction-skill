import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from shortcast.appearance import main, persistence, scan, upper_patch


class PatchTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((352, 640, 3), (60, 190, 215), np.uint8)
        self.ids = np.full((176, 320, 3), 255, np.uint8)
        self.ids[24:145, 90:230] = (0, 255, 0)

    def test_selected_id_only_and_half_resolution(self):
        self.frame[65:99, 230:360] = (20, 65, 118)
        self.assertIsNone(upper_patch(self.frame, self.ids, "red"))
        value = upper_patch(self.frame, self.ids, "green")
        self.assertGreater(value, 0.15)
        self.assertEqual(
            value, upper_patch(self.frame, np.repeat(np.repeat(self.ids, 2, 0), 2, 1), "green")
        )

    def test_eyes_and_lower_region_ignored(self):
        self.frame[50:120, 222:316] = (0, 0, 0)
        self.frame[56:70, 372:379] = (20, 65, 118)
        self.frame[149:278, 210:409] = (20, 65, 118)
        self.assertEqual(upper_patch(self.frame, self.ids, "green"), 0)

    def test_bottom_sliver_cannot_clear_review(self):
        self.ids[:169] = 255
        self.ids[169:, 100:210] = (0, 255, 0)
        self.assertIsNone(upper_patch(self.frame, self.ids, "green"))

    def test_too_small_after_erosion_is_missing_even_when_brown(self):
        self.frame[:] = (20, 65, 118)
        for width, height in [(40, 40), (44, 88), (88, 12)]:
            self.ids[:] = 255
            self.ids[20 : 20 + height // 2, 80 : 80 + width // 2] = (0, 255, 0)
            value = upper_patch(self.frame, self.ids, "green")
            self.assertIsNone(value)
            self.assertIsNone(persistence([value] * 30)["review"])

    def test_invalid_slot_label_size_or_pixel_type(self):
        for img, mask, slot in [
            (self.frame, self.ids, "yellow"),
            (self.frame, self.ids[:100], "green"),
            (self.frame.astype(float), self.ids, "green"),
        ]:
            with self.assertRaises(ValueError):
                upper_patch(img, mask, slot)


class PersistenceTests(unittest.TestCase):
    def test_exact_threshold_and_tail(self):
        hit = [0.15] * 24
        got = persistence([0] * 30 + hit)
        self.assertTrue(got["review"])
        self.assertEqual(got["segments"], [dict(span=[30, 54], hits=24, first_confirmed_frame=53)])
        self.assertFalse(persistence([0] * 30 + hit[:-1])["review"])
        self.assertFalse(persistence([0.149] * 40)["review"])

    def test_overlapping_windows_do_not_duplicate_hits(self):
        values = [1, 0] + [1] * 23 + [0] * 6 + [1]
        self.assertEqual(
            persistence(values)["segments"],
            [dict(span=[0, 32], hits=25, first_confirmed_frame=29)],
        )

    def test_short_and_missing_ranges_are_indeterminate(self):
        for data in ([0.9] * 29, [None] * 31, [1.0] * 15 + [None] + [1.0] * 20):
            r = persistence(data)
            self.assertIsNone(r["review"])
            self.assertIsNone(r["score"])
            self.assertEqual(r["windows"], 0)

    def test_gaps_never_bridge_and_keep_frame_numbers(self):
        hit = [0.42] * 31
        r = persistence(hit + [None] + hit)
        self.assertEqual(r["missing"], [[31, 32]])
        self.assertEqual(r["windows"], 4)
        self.assertEqual([s["span"] for s in r["segments"]], [[0, 31], [32, 63]])
        self.assertEqual(r["segments"][1]["first_confirmed_frame"], 61)

    def test_brute_force_windows(self):
        rng = np.random.default_rng(8842)
        for _ in range(80):
            x = rng.choice([0, 0.12, 0.15, 0.85, 0.93, 0.99, 1.0], 140).tolist()
            r = persistence(x)
            self.assertEqual(r["score"], max(sorted(x[i : i + 30])[6] for i in range(111)))
            self.assertEqual(
                r["review"], any(sum(v >= 0.15 for v in x[i : i + 30]) >= 24 for i in range(111))
            )
            seen = set()
            for part in r["segments"]:
                start, stop = part["span"]
                hits = {i for i in range(start, stop) if x[i] >= 0.15}
                self.assertFalse(seen & hits)
                seen.update(hits)
                self.assertEqual(len(hits), part["hits"])

    def test_reject_invalid_fractions(self):
        for value in ([], [-0.01], [1.2], [float("inf")], [float("nan")], [[0.2]]):
            with self.assertRaises(ValueError):
                persistence(value)


class ScanTests(unittest.TestCase):
    def setUp(self):
        self.m = dict(
            actors=[dict(id="gold", slot="red")], fps=15, frames=30, padded=33, width=96, height=64
        )

        def start(name, **kwargs):
            stub = patch("shortcast.appearance." + name, **kwargs)
            self.addCleanup(stub.stop)
            return stub.start()

        start("inspect_job", return_value=self.m)
        start("check_clip")
        start("digest", return_value="sha")
        self.frame = np.full((64, 96, 3), (20, 65, 118), np.uint8)
        self.ids = np.full((32, 48, 3), (0, 0, 255), np.uint8)
        self.f, self.masks = unittest.mock.Mock(), unittest.mock.Mock()
        self.f.read.side_effect = [(True, self.frame)] * 30 + [(False, None)]
        self.masks.read.return_value = (True, self.ids)
        start("cv.VideoCapture", side_effect=[self.f, self.masks])

    def test_cli_counts_real_frames_only(self):
        with redirect_stdout(io.StringIO()) as buf:
            main(["job", "--actor", "gold", "--video", "video.mp4"])
        self.assertTrue(json.loads(buf.getvalue())["review"])
        self.assertEqual(self.masks.read.call_count, 30)
        self.f.release.assert_called_once()
        self.masks.release.assert_called_once()

    def test_unaligned_input_releases_captures(self):
        self.masks.read.return_value = (False, None)
        with self.assertRaisesRegex(ValueError, "F0"):
            scan(Path("job"), "gold")
        self.f.release.assert_called_once()
        self.masks.release.assert_called_once()

    def test_missing_id_or_wrong_fps_rejected(self):
        with self.assertRaises(ValueError):
            scan(Path("job"), "unknown")
        self.m["fps"] = 30
        with self.assertRaises(ValueError):
            scan(Path("job"), "gold")
