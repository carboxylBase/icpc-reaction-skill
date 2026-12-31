"""Local texture checks, including one-frame defects and soft evidence."""

import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from shortcast.audit import _features, scan, texture


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.full((72, 128), 255, np.uint8)
        self.raw = np.random.default_rng(821).integers(0, 256, (72, 128, 3), dtype=np.uint8)
        self.clear = np.full_like(self.raw, (210, 123, 35))
        self.spot = self.clear.copy()
        self.spot[18:48, 36:66] = self.raw[18:48, 36:66]

    def test_local_only_inside_track(self):
        self.assertIs(texture(self.mask, _features(self.raw, self.spot)), True)
        self.mask[:, :81] = 0
        self.assertIs(texture(self.mask, _features(self.raw, self.spot)), False)

    def test_unknown_flat_or_too_small(self):
        self.assertIsNone(texture(self.mask, _features(self.clear, self.clear)))
        self.mask[:60] = 0
        self.assertIsNone(texture(self.mask, _features(self.raw, self.raw)))

    def fake(self, outputs):
        manifest = {
            "width": 256,
            "height": 144,
            "frames": 5,
            "actors": [{"id": "hero", "slot": "red"}, {"id": "out", "slot": "blue"}],
        }
        ids = np.zeros_like(self.raw)
        ids[..., 2] = 255
        clips = []
        for frames in [[self.raw] * 6, outputs, [ids] * 6]:
            cap = Mock()
            cap.isOpened.return_value = True
            cap.read.side_effect = [(True, f) for f in frames] + [(False, None)]
            clips.append(cap)
        with patch("shortcast.audit.cv.VideoCapture", side_effect=clips):
            try:
                return scan(Path("x"), manifest)
            finally:
                for c in clips:
                    c.release.assert_called_once()

    def test_start_middle_end_padding_and_invisible(self):
        r = self.fake([self.spot, self.clear, self.spot, self.clear, self.spot, self.spot])
        self.assertEqual(r["hero"]["source_texture"], [[0, 1], [2, 3], [4, 5]])
        self.assertEqual(r["hero"]["visible"], [[0, 5]])
        self.assertEqual(r["out"]["visible"], [])
        self.assertEqual(r["out"]["insufficient_texture"], [])
        self.assertEqual(r["out"]["source_texture"], [])

    def test_decode_failure(self):
        with self.assertRaisesRegex(ValueError, "frame 1"):
            self.fake([self.spot])
