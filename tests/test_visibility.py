"""Offline tests with synthetic masks and known per-ID frame measurements."""

import json
import unittest

import numpy as np

from shortcast.media import SLOTS
from shortcast.planning import analyse
from shortcast.visibility import plan_visibility


class VisibilityTests(unittest.TestCase):
    def test_late_entry_occlusion_reentry_and_distinct_anchors(self):
        area = [0, 0, 50, 80, 80, 0, 0, 70, 80, 90, 0, 0, 0, 40, 60, 60, 0]
        scores = [0, 0, 1, 5, 3, 999, 0, 4, 12, 8, 0, 0, 0, 1, 4, 2, 0]
        result = plan_visibility({"guest": dict(sizes=area, scores=scores)})
        self.assertEqual(result["frames"], len(area))
        self.assertEqual(
            result["appearances"]["guest"],
            [
                dict(start=2, end=10, gaps=[[5, 7]], anchor=8, anchor_basis="score"),
                dict(start=13, end=16, gaps=[], anchor=14, anchor_basis="score"),
            ],
        )
        self.assertEqual(
            [(v["frame"], v["type"]) for v in result["events"]],
            [(2, "enter"), (10, "exit"), (13, "reenter"), (16, "exit")],
        )
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_disjoint_actors_same_frame_handoff_no_fake_final_exit(self):
        result = plan_visibility({"a": [0, 0, 0, 1, 1, 1], "b": [50, 50, 50, 0, 0, 0]})
        self.assertEqual(
            result["events"],
            [
                dict(frame=0, actor="b", type="present"),
                dict(frame=3, actor="b", type="exit"),
                dict(frame=3, actor="a", type="enter"),
            ],
        )
        self.assertEqual(result["appearances"]["a"][0]["anchor"], 4)

    def test_transient_detections_never_set_scale_or_extend_exit(self):
        area = [10000, 10000, 0, 10, 10, 10, 0, 10000, 0, 0, 10, 10]
        result = plan_visibility({"guest": area, "absent": np.zeros(len(area))})
        self.assertEqual(result["appearances"]["absent"], [])
        self.assertEqual(
            result["appearances"]["guest"],
            [dict(start=3, end=6, gaps=[], anchor=4, anchor_basis="area")],
        )
        for values in ([1, 1], [1, 0, 1, 0, 1], [0, 0, 0]):
            self.assertEqual(plan_visibility({"x": values})["events"], [])

    def test_hysteresis_backfills_faint_edge_and_retains_weak_tail(self):
        # At scale 100, 5 is enough to continue, but cannot trigger an entry.
        area = [0, 5, 5, 5, 5, 5, 0, 5] + [100] * 10 + [5, 5, 5, 2, 0]
        (span,) = plan_visibility({"x": area})["appearances"]["x"]
        self.assertEqual((span["start"], span["end"]), (7, 21))
        self.assertIn(span["anchor"], range(8, 18))
        longer_edge = [5] * 6 + [100] * 10
        (span,) = plan_visibility({"x": longer_edge})["appearances"]["x"]
        self.assertEqual(span["start"], 4)

    def test_zero_scores_use_area_and_do_not_prefer_one_oversized_mask(self):
        for area in ([1000, 20, 30, 40, 40], [10, 1000, 10, 40, 40], [40, 40, 10, 10, 1000]):
            track = dict(sizes=area, scores=np.zeros(len(area)))
            (span,) = plan_visibility({"x": track})["appearances"]["x"]
            self.assertEqual(span["anchor_basis"], "area")
            self.assertEqual(area[span["anchor"]], 40)

    def test_mask_and_existing_analysis_inputs(self):
        actor = dict(id="guest", slot="red")
        ids = np.full((16, 64, 96, 3), 255, np.uint8)
        ids[4:7, 25:45, 0:5] = SLOTS["red"]
        ids[7:, 12:45, 15:37] = SLOTS["red"]
        gray = np.zeros(ids.shape[:3], np.uint8)
        track = analyse(ids, actor, gray)
        mask = (ids == SLOTS["red"]).all(axis=-1)
        for data, basis in [(mask, "area"), (track, "score")]:
            (span,) = plan_visibility({"guest": data})["appearances"]["guest"]
            self.assertEqual((span["start"], span["end"]), (4, 16))
            self.assertEqual(span["anchor_basis"], basis)
            self.assertIn(span["anchor"], range(7, 16))
            self.assertIsNotNone(track["poses"][span["anchor"]])

    def test_multiple_short_gaps_and_configurable_boundaries(self):
        area = [0, 8, 8, 0, 8, 8, 0, 8, 8, 0]
        self.assertFalse(plan_visibility({"x": area})["events"])
        merged = plan_visibility({"x": area}, min_frames=2, max_gap=1)
        (span,) = merged["appearances"]["x"]
        self.assertEqual(span["gaps"], [[3, 4], [6, 7]])
        self.assertGreater(area[span["anchor"]], 0)
        split = plan_visibility({"x": area}, min_frames=2, max_gap=0)
        self.assertEqual(len(split["appearances"]["x"]), 3)

    def test_invalid_tracks_or_options(self):
        for tracks in (
            {},
            {"": [1]},
            {"x": []},
            {"x": [0, -1]},
            {"x": [np.nan]},
            {"x": [[1, 1]]},
            {"x": np.zeros((3, 8, 8), dtype=np.uint8)},
            {"x": dict(scores=[1])},
            {"x": dict(sizes=[1], scores=[np.inf])},
            {"x": dict(sizes=[1], scores=[1, 2])},
            {"x": [1], "y": [1, 2]},
        ):
            with self.subTest(tracks=tracks), self.assertRaises(ValueError):
                plan_visibility(tracks)
        for options in (
            dict(hold=0),
            dict(hold=0.3, enter=0.2),
            dict(enter=2),
            dict(min_frames=False),
            dict(min_frames=0),
            dict(max_gap=-1),
            dict(max_gap=0.5),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                plan_visibility({"x": [1, 1, 1]}, **options)
