"""Box selection tests run without a graphical display or external services."""

import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

from shortcast import boxes


class BoxTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.src = self.root / "config.json"
        self.out = self.root / "boxed.json"
        self.cfg = dict(
            source="clips/short.mp4",
            roi=[12, 4, 256, 128],
            start=10,
            frames=10,
            anchor=3,
            width=128,
            height=64,
            actors=[
                dict(id="甲", slot="red", reference="refs/left.png"),
                dict(id="乙", slot="blue", reference="refs/right.png"),
            ],
        )
        self.select = self._patch(patch.object(boxes.cv, "selectROI"))
        self.close = self._patch(patch.object(boxes.cv, "destroyWindow"))
        self.prepare = self._patch(patch.object(boxes, "prepare_drive"))
        self.capture = self._patch(patch.object(boxes.cv, "VideoCapture")).return_value
        self.capture.read.return_value = True, np.zeros((64, 128, 3), np.uint8)
        self._patch(patch.dict(os.environ, DISPLAY="mock"))
        self._patch(redirect_stdout(StringIO()))

    def _patch(self, context):
        result = context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        return result

    def run_cli(self, *extra):
        self.src.write_text(json.dumps(self.cfg), encoding="utf-8")
        boxes.main([str(self.src), "-o", str(self.out), *extra])

    def test_order_relative_boxes_and_original_preserved(self):
        self.select.side_effect = [(16, 8, 32, 32), (64, 0, 64, 64)]
        self.run_cli()
        saved = boxes.load(self.out)
        self.assertEqual(boxes.load(self.src), self.cfg)
        self.assertEqual(saved["source"], self.cfg["source"])
        self.assertEqual(saved["actors"][0]["box"], [0.125, 0.125, 0.25, 0.5])
        self.assertEqual(saved["actors"][1]["box"], [0.5, 0, 0.5, 1])
        self.assertEqual(self.capture.grab.call_count, 3)
        self.capture.release.assert_called_once()
        self.assertEqual(self.close.call_count, 2)
        source, drive, cfg, *params = self.prepare.call_args.args
        self.assertEqual(source, (self.root / self.cfg["source"]).resolve())
        self.assertEqual(cfg["roi"], self.cfg["roi"])
        self.assertEqual(params, [10, 10, 13, 128, 64])
        self.assertFalse(drive.parent.exists())

    def test_anchor_zero_override_and_rebased_paths(self):
        self.out = self.root / "configs" / "boxed.json"
        self.select.return_value = (0, 0, 20, 20)
        self.run_cli("--anchor", "0")
        saved = boxes.load(self.out)
        self.assertEqual(saved["anchor"], 0)
        self.capture.grab.assert_not_called()
        self.assertEqual(saved["source"], "../clips/short.mp4")
        self.assertEqual(saved["actors"][1]["reference"], "../refs/right.png")

    def test_cancel_second_actor_writes_nothing(self):
        self.select.side_effect = [(16, 8, 32, 32), (0, 0, 0, 0)]
        with self.assertRaisesRegex(ValueError, "取消"):
            self.run_cli()
        self.assertFalse(self.out.exists())
        self.assertEqual(boxes.load(self.src), self.cfg)
        self.assertEqual(self.close.call_count, 2)

    def test_no_gui_backend(self):
        self.select.side_effect = cv.error("not implemented")
        self.close.side_effect = cv.error("not implemented")
        with self.assertRaisesRegex(RuntimeError, "GUI"):
            self.run_cli()
        self.assertFalse(self.out.exists())

    def test_no_display_does_not_call_highgui(self):
        with patch.object(boxes.sys, "platform", "linux"), patch.dict(os.environ, clear=True):
            with self.assertRaisesRegex(RuntimeError, "图形桌面"):
                self.run_cli()
        self.select.assert_not_called()
        self.prepare.assert_not_called()

    def test_refuses_existing_output_mask_or_out_of_range_anchor(self):
        with self.assertRaisesRegex(ValueError, "anchor"):
            self.run_cli("--anchor", "10")
        self.cfg["mask"] = "old.mkv"
        with self.assertRaisesRegex(ValueError, "mask"):
            self.run_cli()
        self.out.write_text("keep", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.run_cli()
        self.assertEqual(self.out.read_text(encoding="utf-8"), "keep")
        self.select.assert_not_called()
        self.prepare.assert_not_called()
