"""Reference color decontamination, including overlap and unchanged defaults."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from shortcast.media import SLOTS
from shortcast.planning import _auto_inset, _extend_matte, make_ref, validate_actors


class MatteTests(unittest.TestCase):
    def test_range(self):
        with self.assertRaisesRegex(ValueError, "matte_path"):
            validate_actors(dict(actors=[dict(id="a", slot="blue")], matte_path="typo"))
        for value in [-1, 9, 3.5, True, None, "3"]:
            actor = dict(id="a", slot="green", matte_inset=value)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "matte_inset"):
                validate_actors({"actors": [actor]})
        for value in [0, 3, 8, "auto"]:
            validate_actors({"actors": [dict(id="a", slot="red", matte_inset=value)]})

    def test_auto_skips_dark_clean_and_partial(self):
        mask = np.zeros((80, 80), bool)
        mask[10:70, 10:70] = True
        pic = np.zeros((80, 80, 3), np.uint8)
        self.assertEqual(_auto_inset(pic, mask), 0)
        pic[mask] = 160
        self.assertEqual(_auto_inset(pic, mask), 0)
        pic[10:13] = 8
        self.assertEqual(_auto_inset(pic, mask), 0)
        pic[mask] = 12
        pic[13:67, 13:67] = 160
        self.assertEqual(_auto_inset(pic, mask), 3)
        self.assertEqual(_auto_inset(pic, np.zeros_like(mask)), 0)

    def test_auto_matches_explicit(self):
        automatic, ids, notes = self._render("auto")
        fixed, expected, _ = self._render(3)
        np.testing.assert_array_equal(automatic, fixed)
        np.testing.assert_array_equal(ids, expected)
        self.assertFalse(notes)

    def test_measured_band_only(self):
        mask = np.zeros((30, 45), bool)
        mask[2:24, 3:37] = True
        mask[18:, 20:] = False
        core = cv.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        pic = np.full((*mask.shape, 3), 42, np.uint8)
        pic[mask] = 0
        pic[core] = [14, 93, 211]
        pic[10:12, 11:14] = 0  # intentional dark facial feature
        before = pic.copy()
        self.assertTrue(_extend_matte(pic, mask, 3))
        self.assertTrue(np.all(pic[mask & ~core] == [14, 93, 211]))
        np.testing.assert_array_equal(before[core | ~mask], pic[core | ~mask])

    def _render(self, inset=None, tiny=False, keep=False):
        actors = [
            dict(id="red", slot="blue", layer=0, head_width=1),
            dict(id="front", slot="green", layer=1, head_width=1),
        ]
        if inset is not None:
            actors[0]["matte_inset"] = inset
        sprites = {}
        for a, bgr in zip(actors, [(10, 78, 200), (44, 180, 12)]):
            rgba = np.zeros((32, 32, 4), np.uint8)
            rgba[..., 3] = 255
            rgba[3:-3, 3:-3, :3] = bgr
            sprites[a["id"]] = rgba
        layout = {
            "red": {"pose": [0.375, 0.25, 0.25 if tiny else 0.5]},
            "front": {"pose": [0.75, 0.25, 0.5]},
        }
        notes = []
        with TemporaryDirectory() as path:
            root = Path(path)
            ref = make_ref(root, "sample", (64, 64), layout, actors, sprites, notes, keep)
            if keep and inset:
                self.assertEqual(ref["matte_fixes"], {"red": 3})
                original = cv.imdecode(
                    np.fromfile(root / ref["vision_image"], np.uint8), cv.IMREAD_COLOR
                )
                np.testing.assert_array_equal(original, self._render()[0])
            else:
                self.assertNotIn("vision_image", ref)
            images = [
                cv.imdecode(np.fromfile(root / ref[key], np.uint8), cv.IMREAD_COLOR)
                for key in ("image", "mask")
            ]
        return images[0], images[1], notes

    def test_per_actor_after_compositing(self):
        original, labels, _ = self._render()
        default, default_labels, _ = self._render(0)
        fixed, after, notes = self._render(3)
        np.testing.assert_array_equal(original, default)
        np.testing.assert_array_equal(labels, default_labels)
        np.testing.assert_array_equal(labels, after)
        red = (labels == SLOTS["blue"]).all(-1)
        np.testing.assert_array_equal(fixed[~red], original[~red])
        self.assertTrue(np.any(fixed[red] != original[red]))
        self.assertTrue(np.all(fixed[red] == [10, 78, 200]))
        self.assertFalse(notes)

    def test_vae_only_keeps_unmodified_clip_image(self):
        left, _, _ = self._render("auto", keep=True)
        right, _, _ = self._render(3)
        np.testing.assert_array_equal(left, right)
        self._render(0, keep=True)

    def test_no_core_skips_and_warns(self):
        original, _, _ = self._render(tiny=True)
        after, _, notes = self._render(8, tiny=True)
        self.assertTrue(any("matte_inset" in note and "red" in note for note in notes))
        np.testing.assert_array_equal(original, after)
