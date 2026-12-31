"""Use in-memory frames to exercise the real OpenCV analysis without a codec."""

import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from shortcast.quality import review_clip

BLUE = {"id": "sky", "slot": "red", "color": "#77a7c9"}
RED = {"id": "rose", "slot": "blue", "color": "#d92a24"}
SKY = (201, 167, 119)  # BGR
ROSE = (52, 42, 213)  # red across the HSV wrap-around
LEFT = np.s_[10:55, :32]
RIGHT = np.s_[10:55, 88:120]


def frame(color=(20, 20, 20)):
    return np.full((72, 128, 3), color, np.uint8)


def capture(frames):
    video = Mock()
    video.isOpened.return_value = True
    video.get.side_effect = {
        cv2.CAP_PROP_FRAME_WIDTH: 128,
        cv2.CAP_PROP_FRAME_HEIGHT: 72,
    }.__getitem__
    video.read.side_effect = [(True, image) for image in frames] + [(False, None)]
    return video


class QualityTests(unittest.TestCase):
    def review(self, drive, masks, rendered, actors=(BLUE,), count=None):
        clips = [capture(seq) for seq in (drive, masks, rendered)]
        manifest = {"actors": actors, "frames": len(rendered) if count is None else count}
        with patch("shortcast.quality.cv2.VideoCapture", side_effect=clips):
            try:
                data = review_clip(Path("drive.mp4"), Path("ids.mkv"), Path("result.mp4"), manifest)
            finally:
                for clip in clips:
                    clip.release.assert_called_once()
        for clip in clips:
            self.assertEqual(clip.read.call_count, manifest["frames"])
        self.assertEqual(json.loads(json.dumps(data, allow_nan=False)), data)
        return data

    def test_entry_middle_dropout_reentry_and_last_frame(self):
        drive = [frame() for _ in range(16)]
        ids = [frame(255) for _ in range(16)]
        rendered = [frame() for _ in range(12)]
        for i in (3, 4, 5, 6, 7, 10, 11):
            ids[i][LEFT] = (0, 0, 255)
        for i in (1, 2, 3):
            rendered[i][RIGHT] = SKY
        for i in (4, 6, 7, 8, 9, 10):
            rendered[i][LEFT] = SKY
        report = self.review(drive, ids, rendered)
        self.assertEqual(report["first_visible"], {"sky": 3})
        self.assertEqual(
            [(f["reason"], f["start"], f["end"]) for f in report["flags"]],
            [
                ("early_entry", 1, 3),
                ("misplaced", 3, 4),
                ("missing", 5, 6),
                ("unexpected", 8, 10),
                ("missing", 11, 12),
            ],
        )
        self.assertEqual(report["flags"][1]["covered"], 0)

    def test_swapped_actors_and_independent_ranges(self):
        ids = frame(0)
        ids[LEFT], ids[RIGHT] = (0, 0, 255), (255, 0, 0)
        correct, swapped, absent = frame(), frame(), frame()
        correct[LEFT], correct[RIGHT] = SKY, ROSE
        swapped[LEFT], swapped[RIGHT] = ROSE, SKY
        absent[RIGHT] = ROSE
        rendered = [
            cv2.resize(img, (256, 144), interpolation=cv2.INTER_NEAREST)
            for img in (correct, swapped, swapped, absent, correct)
        ]
        report = self.review([frame()] * 5, [ids] * 5, rendered, (BLUE, RED))
        self.assertEqual(
            [(f["actor"], f["reason"], f["start"], f["end"]) for f in report["flags"]],
            [("sky", "misplaced", 1, 3), ("rose", "misplaced", 1, 3), ("sky", "missing", 3, 4)],
        )

    def test_background_color_and_speckles_are_not_a_character(self):
        original, result = frame(), frame()
        original[RIGHT] = SKY
        result[RIGHT] = (161, 134, 92)  # same sign in shadow
        result[1::5, :80:5] = SKY
        ids = frame(255)
        ids[0, 0] = (0, 0, 255)
        entered = ids.copy()
        entered[LEFT] = (0, 0, 255)
        report = self.review([original] * 2, [ids, entered], [result] * 2)
        (flag,) = report["flags"]
        self.assertEqual((flag["reason"], flag["start"]), ("missing", 1))

    def test_unchanged_source_clothes_do_not_pass(self):
        original, ids = frame(), frame(255)
        original[LEFT] = SKY
        ids[LEFT] = (0, 0, 255)
        report = self.review([original], [ids], [original.copy()])
        self.assertEqual(report["flags"][0]["reason"], "missing")

    def test_empty_track_warns_and_cannot_establish_entry(self):
        painted = frame()
        painted[LEFT] = SKY
        report = self.review([frame()], [frame(255)], [painted])
        self.assertIsNone(report["first_visible"]["sky"])
        self.assertIn("sky", report["warnings"][0])
        self.assertEqual(report["flags"][0]["reason"], "unexpected")

    def test_missing_color_skips_decode_and_malformed_color_is_rejected(self):
        spec = {"frames": 1, "actors": [{"id": "plain", "slot": "blue"}]}
        with patch("shortcast.quality.cv2.VideoCapture") as open_video:
            report = review_clip(Path("s"), Path("m"), Path("r"), spec)
            self.assertIn("plain", report["warnings"][0])
            self.assertEqual(report["flags"], [])
            spec["actors"][0]["color"] = "#aa  bb"
            with self.assertRaisesRegex(ValueError, "#RRGGBB"):
                review_clip(Path("s"), Path("m"), Path("r"), spec)
            open_video.assert_not_called()

    def test_skip_uncolored_actor_and_check_neutral_actor(self):
        ids, painted = frame(255), frame()
        ids[LEFT], ids[RIGHT] = (0, 0, 255), (0, 255, 0)
        painted[RIGHT] = (233, 233, 233)
        actors = [
            {"id": "none", "slot": "red"},
            {"id": "snow", "slot": "green", "color": "#ffffff"},
        ]
        report = self.review([frame()], [ids], [painted], actors)
        self.assertEqual(report["flags"], [])
        self.assertIn("none", report["warnings"][0])
        self.assertEqual(report["first_visible"], {"snow": 0})

    def test_truncated_output_raises_and_releases_inputs(self):
        with self.assertRaisesRegex(ValueError, "frame 1.*result.mp4"):
            self.review([frame()] * 2, [frame(0)] * 2, [frame()], count=2)


if __name__ == "__main__":
    unittest.main()
