"""Offline opt-in job validation using tiny encoded videos and no model calls."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np

from shortcast.graph import build_graph
from shortcast.media import binary, digest, dump, ff, load, probe, write_ids
from shortcast.pair import validate
from shortcast.pipeline import inspect_job, render
from shortcast.replay import replay_graph
from shortcast.shoulder import prepare_shoulder


def videos(graph):
    return {v["inputs"]["file"] for v in graph.values() if v["class_type"] == "LoadVideo"}


class ShoulderJobTests(unittest.TestCase):
    def setUp(self):
        try:
            binary()
        except ValueError:
            self.skipTest("FFmpeg required")
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name) / "old"
        self.out = self.base.with_name("new")
        files = self.base / "files"
        files.mkdir(parents=True)
        ff(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x160:rate=15",
            "-frames:v",
            17,
            "-c:v",
            "libx264",
            files / "drive.mp4",
        )
        labels = np.full((16, 80, 160, 3), 255, np.uint8)
        labels[2:, :23, :24] = [0, 0, 255]
        labels[2:11, 23:59, :4] = [0, 0, 255]
        labels[11:, 23:59, :18] = [0, 0, 255]
        write_ids(files / "ids.mkv", labels, 17)
        # The renderer is mocked. References are only checked for hash preservation.
        for name in ("ref.png", "id.png"):
            (files / name).write_bytes(b"reference")
        self.m = dict(
            version=1,
            source=dict(start=100),
            seed=22,
            steps=6,
            fps=15,
            frames=16,
            padded=17,
            width=320,
            height=160,
            strategy="auto",
            actors=[dict(id="blue", slot="red", visible=[[2, 16]], candidate=13)],
            windows=[
                dict(
                    start=s,
                    length=length,
                    overlap=ov,
                    prompt="test",
                    refs=[dict(image="ref.png", mask="id.png")],
                )
                for s, length, ov in [(0, 9, 0), (4, 13, 5)]
            ],
            assets={p.name: digest(p) for p in files.iterdir()},
        )
        dump(self.base / "manifest.json", self.m)
        (self.base / "submission.json").write_text("{}", encoding="utf8")

    def test_render_uses_cues_and_review_keeps_originals(self):
        result = prepare_shoulder(self.base, self.out, actor="blue")
        self.assertEqual(inspect_job(self.out), result)
        self.assertEqual(result["shoulder_trial"]["donor"], 12)
        self.assertEqual(inspect_job(self.base), self.m)
        self.assertEqual(self.m["windows"], result["windows"])
        self.assertFalse((self.out / "submission.json").exists())
        for name, h in self.m["assets"].items():
            self.assertEqual(digest(self.out / "files" / name), h)
        self.assertEqual(probe(self.out / "files/shoulder.mkv"), (320, 160, 15, 17))
        self.assertEqual(probe(self.out / "files/shoulder_id.mkv"), (160, 80, 15, 17))
        self.assertEqual(probe(self.out / "tracks.mp4")[-1], 16)
        engine = Mock()
        render(self.out, engine, check=True)
        g = load(self.out / "prompt.json")["prompt"]
        engine.check.assert_called_once_with(g)
        self.assertEqual(
            videos(g), {"shortcast_preview/shoulder.mkv", "shortcast_preview/shoulder_id.mkv"}
        )
        self.assertEqual(
            videos(build_graph(self.m, "old", "out")), {"old/drive.mp4", "old/ids.mkv"}
        )
        cut = replay_graph(result, 1, "cut", "out", history="prev.mp4", drive="crop.mkv")
        self.assertEqual(videos(cut), {"cut/prev.mp4", "cut/crop.mkv", "cut/shoulder_id.mkv"})
        with self.assertRaisesRegex(ValueError, "unmodified motion inputs"):
            validate(self.base, self.out)
        with self.assertRaises(ValueError):
            prepare_shoulder(self.out, self.out.with_name("again"), actor="blue")
        (self.out / "files/shoulder.mkv").write_bytes(b"damaged")
        with self.assertRaises(ValueError):
            inspect_job(self.out)

    def test_no_partial_output_or_overwrite(self):
        for actor, side in [("unknown", "left"), ("blue", "right")]:
            with self.assertRaises(ValueError):
                prepare_shoulder(self.base, self.out, actor=actor, side=side)
            self.assertFalse(self.out.exists())
        with self.assertRaises(ValueError):
            prepare_shoulder(self.base, self.base / "nested", actor="blue")
        with self.assertRaises(FileExistsError):
            prepare_shoulder(self.base, self.base, actor="blue")

    def test_rejected_control_mismatch(self):
        for trial in (None, {"mode": "unknown"}, {"mode": "grow"}):
            dump(self.base / "manifest.json", self.m | dict(shoulder_trial=trial))
            with self.assertRaises(ValueError):
                inspect_job(self.base)
