"""Tests for optional local face screening, with no video or network I/O."""

import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from shortcast.residual import _candidates, _cascade, residual_flags


def blank():
    return np.zeros((100, 160, 3), np.uint8)


def capture(frames):
    cap = Mock()
    cap.isOpened.return_value = True
    cap.read.side_effect = [(True, f) for f in frames] + [(False, None)]
    return cap


def detector(boxes, votes):
    model = Mock()
    model.detectMultiScale2.return_value = (boxes, votes)
    return model


# Frames are 100 pixels high, so the proposal stage adds 28 columns on each side.
FACE = (58, 10, 40, 40)
EYE = (24, 15, 18, 18)
BLUE = {"id": "sky", "slot": "red", "color": "#77a7c9"}


class ResidualTests(unittest.TestCase):
    def review(self, labels, frames, total, face, eye, actors=(BLUE,)):
        source = capture(labels)
        output = capture(frames)
        with (
            patch("shortcast.residual._cascade", side_effect=[face, eye]),
            patch("shortcast.residual.cv.VideoCapture", side_effect=[source, output]),
        ):
            try:
                flags = residual_flags(
                    Path("ids.mkv"), Path("result.mp4"), {"actors": actors, "frames": total}
                )
            finally:
                source.release.assert_called_once()
                output.release.assert_called_once()
        self.assertEqual(source.read.call_count, total)
        self.assertEqual(output.read.call_count, total)
        self.assertEqual(json.loads(json.dumps(flags, allow_nan=False)), flags)
        return flags

    def test_last_single_frame_and_unpadded_ranges(self):
        mask = blank()
        mask[:, :80, 2] = 255
        face = detector([FACE], [9])
        eye = detector([EYE], [8])
        labels = [mask, mask, blank(), mask, mask, mask]
        flags = self.review(labels, [blank()] * 4, 4, face, eye)
        self.assertEqual([(f["start"], f["end"]) for f in flags], [(0, 2), (3, 4)])
        self.assertEqual(flags[1]["reason"], "face_like")
        self.assertEqual(flags[1]["actor"], "sky")
        self.assertEqual(flags[1]["box_xywh"], [0.1875, 0.1, 0.25, 0.4])

    def test_distant_and_tangential_background_faces_are_ignored(self):
        mask = blank()
        mask[:, :35, 2] = 255
        face = detector([FACE, (138, 25, 35, 35)], [9, 10])
        eye = detector([EYE], [9])
        self.assertEqual(self.review([mask], [blank()], 1, face, eye), [])
        eye.detectMultiScale2.assert_not_called()

    def test_occluded_face_uses_upper_region_to_select_actor(self):
        mask = blank()
        mask[:30, :, 2] = 255
        mask[30:, :, 0] = 255
        actors = (BLUE, {"id": "other", "slot": "blue"})
        (flag,) = self.review(
            [mask], [blank()], 1, detector([FACE], [11]), detector([EYE], [4]), actors
        )
        self.assertEqual(flag["actor"], "sky")

    def test_eye_band_requires_majority_overlap(self):
        # The two spurious proposals in the first clip's retake at frames
        # 140 and 142 covered only about 45% of the tracked eye band.
        partial, half = blank(), blank()
        partial[:, :48, 2] = 255
        half[:, :50, 2] = 255
        (flag,) = self.review(
            [partial, half], [blank()] * 2, 2, detector([FACE], [4]), detector([EYE], [14])
        )
        self.assertEqual((flag["start"], flag["end"]), (1, 2))

    def test_reflected_edges_use_only_the_visible_box(self):
        mask = blank()
        mask[:, :25, 2] = 255
        face = detector([(8, 10, 40, 40), (0, 20, 32, 32)], [7, 33])
        (flag,) = self.review([mask], [blank()], 1, face, detector([EYE], [8]))
        self.assertEqual(flag["box_xywh"], [0, 0.1, 0.125, 0.4])

    def test_eye_confirmation_and_cartoon_suppression(self):
        mask = blank()
        mask[:, :, 2] = 255
        mascot = blank()
        mascot[:] = (201, 167, 119)
        face = detector([FACE], [10])
        self.assertEqual(self.review([mask], [blank()], 1, face, detector([], [])), [])
        self.assertEqual(self.review([mask], [mascot], 1, face, detector([EYE], [9])), [])
        self.assertTrue(self.review([mask], [mascot], 1, face, detector([EYE], [27])))

    def test_short_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "1"):
            self.review([blank()] * 2, [blank()], 2, detector([], []), detector([], []))

    def test_real_local_cascades_on_empty_frame(self):
        self.assertEqual(
            _candidates(
                blank(),
                blank(),
                [("sky", "red", None)],
                _cascade("frontalface_default"),
                _cascade("eye"),
            ),
            {},
        )


if __name__ == "__main__":
    unittest.main()
