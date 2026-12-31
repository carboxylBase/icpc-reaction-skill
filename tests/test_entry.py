"""Exercise late-entry planning and its opt-in boundary without a video backend."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from shortcast.graph import build_graph
from shortcast.media import SLOTS, digest
from shortcast.planning import _entry_windows, plan, validate_actors, windows


def tracks(*ranges):
    return {str(i): {"visible": spans} for i, spans in enumerate(ranges)}


class EntryWindowTests(unittest.TestCase):
    def test_joint_arrival_and_padding(self):
        data = tracks([[0, 41]], [[18, 41]], [[18, 41]])
        self.assertEqual(_entry_windows(41, data), [(0, 17, 0), (12, 29, 5)])
        for n in range(14, 82):
            for entry in range(9, n - 4):
                first, second = _entry_windows(n, tracks([[0, n]], [[entry, n]]))
                start, length, overlap = second
                self.assertEqual(first, (0, start + 5, 0))
                self.assertIn(entry - first[1], range(4))
                self.assertEqual(overlap, 5)
                for count in (first[1], length):
                    self.assertEqual(count % 4, 1)
                    self.assertLessEqual(count, 81)
                self.assertEqual(start + length, windows(n)[0][1])

    def test_unsupported_tracks(self):
        for n, data in [
            (41, tracks([[0, 41]])),
            (41, tracks([[2, 41]], [[18, 41]])),
            (41, tracks([[0, 41]], [[8, 41]])),
            (41, tracks([[0, 41]], [[37, 41]])),
            (41, tracks([[0, 41]], [[10, 41]], [[18, 41]])),
            (41, tracks([[0, 33]], [[18, 41]])),
            (41, tracks([[0, 41]], [[18, 22], [25, 41]])),
            (82, tracks([[0, 82]], [[18, 82]])),
        ]:
            with self.subTest(n=n, data=data):
                self.assertIsNone(_entry_windows(n, data))

    def test_boolean_auto_only(self):
        actors = [dict(id="red", slot="red")]
        for value in (0, 1, None, "false", "true", []):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "entry_split"):
                validate_actors(dict(actors=actors, entry_split=value))
        for strategy in ("single", "manual", "first_visible"):
            cfg = dict(actors=actors, strategy=strategy)
            validate_actors(dict(cfg, entry_split=False))
            with self.subTest(strategy=strategy), self.assertRaisesRegex(ValueError, "entry_split"):
                validate_actors(dict(cfg, entry_split=True))


class EntryPlanTests(unittest.TestCase):
    def setUp(self):
        self.spec = dict(width=192, height=128, frames=41, fps=15, steps=6, seed=123)
        self.cfg = dict(
            actors=[dict(id=k, slot=k, head_width=1) for k in ("red", "green", "blue")],
            events=[
                dict(start=12, end=17, text="anchor action"),
                dict(start=17, end=18, text="new action"),
            ],
        )
        self.ids = np.full((41, 64, 96, 3), 255, np.uint8)
        self.ids[:10, 15:50, 34:49] = SLOTS["red"]
        self.ids[10:, 15:50, 42:57] = SLOTS["red"]
        self.ids[:, 15:50, 73:88] = SLOTS["green"]
        self.ids[18:21, 15:35, 8:13] = SLOTS["blue"]
        self.ids[21:, 15:50, 5:20] = SLOTS["blue"]

    def planned(self, **options):
        sprites = {k: np.full((24, 16, 4), (*v, 255), np.uint8) for k, v in SLOTS.items()}
        with TemporaryDirectory() as tmp, patch("shortcast.planning.cv.VideoCapture") as capture:
            capture.return_value.read.return_value = (True, np.zeros((128, 192, 3), np.uint8))
            root = Path(tmp)
            m = plan(self.cfg | options, root, root, self.ids, self.spec, sprites)
            assets = [
                (digest(root / ref["image"]), digest(root / ref["mask"]))
                for win in m["windows"]
                for ref in win["refs"]
            ]
            return m, assets

    def test_default_auto_and_split_use_same_two_layouts(self):
        default, assets = self.planned()
        self.assertEqual(self.planned(strategy="auto", entry_split=False), (default, assets))
        self.assertNotIn("entry_split", default)
        (original,) = default["windows"]
        self.assertEqual(len(original["refs"]), 2)
        self.assertIn("after 1.20 seconds", original["prompt"])

        m, split_assets = self.planned(entry_split=True)
        self.assertIs(m["entry_split"], True)
        self.assertEqual(m["strategy"], "auto")
        self.assertEqual(split_assets, assets)
        first, second = m["windows"]
        (main,) = first["refs"]
        (extra,) = second["refs"]
        self.assertEqual(set(main["placement"]), {"red", "green"})
        self.assertEqual(extra["placement"]["red"], main["placement"]["red"])
        self.assertEqual(extra["placement"]["red"]["frame"], 0)
        self.assertGreaterEqual(extra["placement"]["blue"]["frame"], 21)
        self.assertNotIn("blue", first["prompt"])
        self.assertIn("blue enters from the left after 0.40 seconds", second["prompt"])
        self.assertIn("anchor action", first["prompt"])
        self.assertNotIn("anchor action", second["prompt"])
        self.assertNotIn("new action", first["prompt"])
        self.assertIn("new action", second["prompt"])

        graph = build_graph(self.spec | m, "trial", "trial")
        nodes = [n["inputs"] for n in graph.values() if n["class_type"] == "WanSCAILToVideo"]
        self.assertEqual(
            [(n["video_frame_offset"], n["length"]) for n in nodes], [(0, 17), (17, 29)]
        )
        anchor = graph[nodes[1]["previous_frames"][0]]["inputs"]
        self.assertEqual((anchor["batch_index"], anchor["length"]), (12, 5))

    def test_interrupted_entry_falls_back_with_warning(self):
        self.ids[25, 15:50, 5:20] = 255
        default, assets = self.planned()
        fallback, fallback_assets = self.planned(strategy="auto", entry_split=True)
        self.assertIs(fallback["entry_split"], False)
        self.assertTrue(fallback["warnings"])
        self.assertEqual(fallback["windows"], default["windows"])
        self.assertEqual(fallback_assets, assets)
