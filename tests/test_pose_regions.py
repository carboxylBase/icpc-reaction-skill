"""Window placement, action timing and opt-in compatibility."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from shortcast.planning import _head_columns, analyse, arm_intervals, plan, validate_actors

ACTOR = dict(id="hero", slot="green", arm_event=dict(side="right", text="A hand goes up."))


def tracked():
    ids = np.full((100, 100, 160, 3), 255, np.uint8)
    ids[:, 15:51, 61:92] = (0, 255, 0)
    ids[:, 50:, 50:120] = (0, 255, 0)
    ids[68:82, 20:55, 102:114] = (0, 255, 0)
    return ids


class PoseRegionTests(unittest.TestCase):
    def test_separate_hand_never_erased(self):
        ids = tracked()
        before = ids.copy()
        gray = np.zeros((100, 100, 160), np.uint8)
        old = analyse(ids, ACTOR, gray)
        master = analyse(ids, dict(ACTOR, head_region="full"), gray)
        stable = analyse(ids, dict(ACTOR, head_region="dominant"), gray)
        self.assertEqual(master, old)
        self.assertGreater(old["poses"][72][0], stable["poses"][72][0])
        self.assertEqual(stable["poses"][72], old["poses"][11])
        self.assertEqual(master["candidate"], stable["candidate"])
        self.assertTrue(np.array_equal(ids, before))

    def test_tie_empty_and_rightmost(self):
        row = np.zeros((5, 16), bool)
        self.assertEqual(len(_head_columns(row, "dominant")), 0)
        row[:, 1:4] = True
        row[:, 10:13] = True
        self.assertTrue(np.array_equal(_head_columns(row, "dominant"), np.where(row)[1]))
        row[:, 13] = True
        self.assertEqual(_head_columns(row, "dominant").min(), 10)

    def test_arm_timing_side_and_single_frame_noise(self):
        ids = tracked()
        ids[73] = ids[0]
        ids[8] = ids[79]
        self.assertEqual(arm_intervals(ids, ACTOR), [(68, 82)])
        self.assertEqual(arm_intervals(ids[:, :, ::-1], ACTOR), [])
        mirror = dict(ACTOR, arm_event=dict(side="left", text="left"))
        self.assertEqual(arm_intervals(ids[:, :, ::-1], mirror), [(68, 82)])
        ids[:50] = 255
        self.assertEqual(arm_intervals(ids, ACTOR), [])
        self.assertEqual(arm_intervals(ids[:10], ACTOR), [])

    def test_static_actor_and_cut(self):
        ids = tracked()
        ids[:] = ids[1]
        self.assertEqual(arm_intervals(ids, ACTOR), [])
        ids = tracked()
        ids[24:60] = np.roll(ids[24:60], 28, axis=2)
        self.assertEqual(arm_intervals(ids, ACTOR), [])

    def test_caption_only_on_second_window(self):
        with TemporaryDirectory() as td, patch("shortcast.planning.cv.VideoCapture") as vid:
            vid.return_value.read.return_value = (True, np.zeros((100, 160, 3), np.uint8))
            ans = plan(
                dict(actors=[ACTOR]),
                Path(td),
                Path(td),
                tracked(),
                dict(width=320, height=200),
                sprites=dict(hero=np.full((24, 20, 4), 255, np.uint8)),
            )
        self.assertEqual(ans["inferred_events"][0]["start"], 68)
        self.assertNotIn("A hand goes up.", ans["windows"][0]["prompt"])
        self.assertIn("A hand goes up.", ans["windows"][1]["prompt"])

    def test_bad_options(self):
        for param in [
            dict(head_region="auto"),
            dict(arm_event=0),
            dict(arm_event=dict(side="left", text=" ")),
            dict(arm_event=dict(side="auto", text="x")),
        ]:
            with self.subTest(param=param), self.assertRaises(ValueError):
                validate_actors(dict(actors=[ACTOR | param]))
