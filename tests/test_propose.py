"""Run the read-only CLI against in-memory captures with no model or media files."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

from shortcast.media import SLOTS
from shortcast.planning import windows
from shortcast.propose import _motion, _sample, main, propose


class Capture:
    def __init__(self, frames):
        self.frames = frames
        self.index = 0
        self.closed = False

    def get(self, key):
        return {cv.CAP_PROP_FRAME_WIDTH: 96, cv.CAP_PROP_FRAME_HEIGHT: 64, cv.CAP_PROP_FPS: 15}[key]

    def read(self):
        if self.index >= len(self.frames):
            return False, None
        self.index += 1
        return True, self.frames[self.index - 1]

    def release(self):
        self.closed = True


class ProposeTests(unittest.TestCase):
    def job(self, n):
        padded = n + (1 - n) % 4
        self.manifest = dict(
            frames=n,
            padded=padded,
            width=96,
            height=64,
            fps=15,
            actors=[dict(id="blue", slot="red")],
            windows=[
                dict(start=s, length=length, overlap=h)
                for s, length, h in windows(n, long_video=True)
            ],
        )
        self.drive = Capture(np.zeros((padded, 64, 96, 3), np.uint8))
        self.ids = Capture(np.full_like(self.drive.frames, 255))
        self.ids.frames[:, 8:48, :30] = SLOTS["red"]
        for mocked in (
            patch("shortcast.propose.load", return_value=self.manifest),
            patch("shortcast.propose.cv.VideoCapture", side_effect=(self.drive, self.ids)),
        ):
            mocked.start()
            self.addCleanup(mocked.stop)

    def cli(self, *args):
        with redirect_stdout(io.StringIO()) as stream:
            main(["job", *args])
        for cap in (self.drive, self.ids):
            self.assertTrue(cap.closed)
            self.assertEqual(cap.index, self.manifest["frames"])
        return json.loads(stream.getvalue())

    def test_short_visibility_only_and_no_padding(self):
        self.job(11)
        self.ids.frames[:4] = 255
        report = self.cli()
        self.assertNotIn("seams", report)
        visibility = report["visibility"]
        self.assertEqual(visibility["events"], [dict(actor="blue", frame=4, type="enter")])
        (span,) = visibility["appearances"]["blue"]
        self.assertEqual((span["start"], span["end"], span["anchor_basis"]), (4, 11, "score"))

    def test_long_metrics_and_explicit_extra_window(self):
        self.job(151)
        self.drive.frames[81:] = (30, 45, 75)
        report = self.cli("--protect", "3:5", "75:84", "--protect", "136:140", "--extra-window")
        seams = report["seams"]
        self.assertEqual(seams["protected"], [[3, 5], [75, 84], [136, 140]])
        self.assertEqual(seams["baseline"]["cuts"], [81])
        self.assertAlmostEqual(seams["baseline"]["mean"], 50.0)
        self.assertEqual(seams["proposed"]["max"], 0.0)
        self.assertEqual(seams["proposed"]["decoded_frames"], 153 + 10)
        for cut in seams["proposed"]["cuts"]:
            self.assertTrue(cut + 3 <= 75 or cut - 5 >= 84)

    def test_lost_tracking_is_not_static_motion(self):
        self.job(151)
        self.ids.frames[80] = 255
        seams = self.cli("--extra-window")["seams"]
        self.assertIsNone(seams["baseline"]["mean"])
        self.assertEqual(seams["protected"], [[79, 82]])
        self.assertEqual(seams["proposed"]["mean"], 0.0)

    def test_other_actor_excluded_and_fastest_valid_actor_used(self):
        actors = [dict(slot="green"), dict(slot="red")]
        ids = np.full((64, 96, 3), 255, np.uint8)
        ids[:, :48] = SLOTS["green"]
        ids[:, 48:] = SLOTS["red"]
        frame = np.zeros_like(ids)
        before = _sample(frame, ids, (96, 64), actors)
        ids[:, 32:48] = SLOTS["red"]
        frame[:, :32], frame[:, 32:48], frame[:, 48:] = 20, 255, 40
        after = _sample(frame, ids, (96, 64), actors)
        self.assertAlmostEqual(_motion(before, after), 40.0)

    def test_reject_bad_intervals_and_truncated_drives(self):
        self.job(151)
        for args in (["--protect", "1:2:3"], ["--protect", "150:152"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["job", *args])
        self.drive.frames = self.drive.frames[:7]
        with self.assertRaisesRegex(ValueError, "7/151"):
            propose(Path("job"))
        self.assertTrue(self.drive.closed and self.ids.closed)


if __name__ == "__main__":
    unittest.main()
