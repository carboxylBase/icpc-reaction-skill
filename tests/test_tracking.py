"""Exercise the real video I/O with a local stand-in for ComfyUI."""

import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from shortcast.media import binary
from shortcast.tracking import SAM_MODEL, track

try:
    FFMPEG = binary()
except ValueError:
    FFMPEG = None
ACTORS = [
    {"id": "blue", "slot": "red", "box": [0.125, 0.25, 0.25, 0.50]},
    {"id": "red", "slot": "green", "box": [0.50, 0.00, 0.25, 0.75]},
    {"id": "gold", "slot": "blue", "box": [0.75, 0.25, 0.25, 0.75]},
]


def _write(path, images):
    height, width = images[0].shape[:2]
    subprocess.run(
        [
            FFMPEG,
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            "15",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "14",
            str(path),
        ],
        input=np.stack(images).tobytes(),
        check=True,
    )


def _read(path):
    capture = cv2.VideoCapture(str(path))
    try:
        frames = []
        while True:
            ok, image = capture.read()
            if not ok:
                break
            frames.append(image)
        return frames
    finally:
        capture.release()


@unittest.skipUnless(FFMPEG, "Set FFMPEG or add ffmpeg to PATH for video I/O")
class TrackingTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.folder = self.root / "shots" / "one"
        self.drive = self.root / "drive.mp4"
        self.calls = []
        self.omit = None
        self.edit_anchor = {}
        # Brightness identifies each source frame. The last two must never be used.
        _write(self.drive, [np.full((72, 128, 3), 20 + 25 * i, np.uint8) for i in range(9)])

    def fake_comfy(self, graph):
        def inputs(kind):
            return [v["inputs"] for v in graph.values() if v["class_type"] == kind]

        filename = inputs("LoadVideo")[0]["file"]
        self.assertTrue(filename.startswith("shots/one/"))
        self.assertEqual(inputs("CheckpointLoaderSimple"), [{"ckpt_name": SAM_MODEL}])
        self.assertEqual(inputs("ImageFromBatch")[0]["batch_index"], 0)
        self.assertEqual(inputs("SCAIL2ColoredMask")[0]["sort_by"], "none")
        self.assertTrue(inputs("SCAIL2ColoredMask")[0]["replacement_mode"])
        self.assertEqual(len(inputs("SaveVideo")), 1)
        count = inputs("SAM3_VideoTrack")[0]["max_objects"]
        self.assertEqual(len(inputs("SAM3_Detect")), count)
        self.assertEqual(len(inputs("ImageBatch")), count - 1)
        self.assertEqual(inputs("PrimitiveBoundingBox")[0], dict(x=64, y=72, width=128, height=144))
        raw = _read(self.root / filename)
        self.assertGreaterEqual(len(raw), 5)
        order = [round((frame.mean() - 20) / 25) for frame in raw]
        self.calls.append(order)
        colors = [(255, 0, 0), (0, 0, 255), (0, 255, 0)]
        masks = []
        for frame, i in zip(raw, order):
            image = np.full_like(frame, 255)
            for j, color in enumerate(colors[:count]):
                if j != self.omit:
                    x = 16 + 32 * i
                    image[64 * j : 64 * j + 32, x : x + 24] = color
            masks.append(image)
        direction = "reverse" if filename.endswith("_reverse.mp4") else "forward"
        if direction in self.edit_anchor:
            self.edit_anchor[direction](masks[0])
        path = self.root / f"result{len(self.calls)}.mp4"
        _write(path, masks)
        return path

    def generate(self, anchor, frames, actors=ACTORS):
        return track(
            self.drive, actors, anchor, frames, self.folder, "shots/one", self.fake_comfy, FFMPEG
        )

    def test_interior_anchor_preserves_order_and_exact_colors(self):
        path = self.generate(2, 7)
        self.assertCountEqual(self.calls, [[2, 1, 0, 0, 0], [2, 3, 4, 5, 6]])
        capture = cv2.VideoCapture(str(path))
        try:
            codec = int(capture.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little")
            self.assertEqual(codec.lower(), b"ffv1")
            self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS), 15)
        finally:
            capture.release()
        output = _read(path)
        self.assertEqual(len(output), 7)
        for i, frame in enumerate(output):
            self.assertEqual(frame.shape, (288, 512, 3))
            self.assertTrue(np.all((frame == 0) | (frame == 255)))
            self.assertTrue(np.isin(frame.sum(axis=2), [255, 765]).all())
            self.assertEqual(frame[-1, -1].tolist(), [255, 255, 255])
            for j, color in enumerate(([0, 0, 255], [0, 255, 0], [255, 0, 0])):
                self.assertEqual(frame[64 * j + 16, 28 + 32 * i].tolist(), color)

    def test_endpoints_and_one_frame(self):
        for anchor, frames, order in [
            (0, 6, list(range(6))),
            (5, 6, list(reversed(range(6)))),
            (0, 1, [0] * 5),
        ]:
            with self.subTest(anchor=anchor, frames=frames):
                path = self.generate(anchor, frames, ACTORS[:1])
                self.assertEqual(self.calls[-1], order)
                output = _read(path)
                self.assertEqual(len(output), frames)
                for i, frame in enumerate(output):
                    self.assertEqual(frame[16, 28 + 32 * i].tolist(), [0, 0, 255])
        self.assertEqual(len(self.calls), 3)

    def test_missing_actor_fails(self):
        self.omit = 1
        with self.assertRaisesRegex(ValueError, "no mask for red"):
            self.generate(0, 5, ACTORS[:2])

    def test_missing_anchor_in_either_scan_fails_even_if_other_frames_have_masks(self):
        for direction in ("reverse", "forward"):
            with self.subTest(direction=direction):
                self.edit_anchor = {direction: lambda frame: frame[64:128].fill(255)}
                with self.assertRaisesRegex(
                    ValueError, f"no mask for red at anchor 2 .*{direction}"
                ):
                    self.generate(2, 7, ACTORS[:2])
        self.assertFalse(list(self.folder.glob("*_ids.mkv")))

    def test_id_swap_with_identical_union_at_anchor_fails(self):
        def swap(frame):
            frame[:64], frame[64:128] = frame[64:128].copy(), frame[:64].copy()

        self.edit_anchor["reverse"] = swap
        with self.assertRaisesRegex(ValueError, "blue disagree at anchor 2 .*IoU"):
            self.generate(2, 7, ACTORS[:2])
        self.assertFalse(list(self.folder.glob("*_ids.mkv")))

    def test_partial_anchor_warns_and_keeps_forward_mask(self):
        # Only a thin slice of the same subject survives in the reverse pass.
        self.edit_anchor["reverse"] = lambda frame: frame[:, 82:].fill(255)
        with self.assertWarnsRegex(RuntimeWarning, "blue disagree at anchor 2 .*IoU"):
            path = self.generate(2, 7, ACTORS[:1])
        self.assertEqual(_read(path)[2][16, 96].tolist(), [0, 0, 255])

    def test_short_result_fails(self):
        short = self.root / "short.mp4"
        _write(short, [np.full((288, 512, 3), (255, 0, 0), np.uint8)] * 3)
        with self.assertRaisesRegex(ValueError, "frame 3"):
            track(
                self.drive, ACTORS[:1], 0, 7, self.folder, "shots/one", lambda graph: short, FFMPEG
            )

    def test_invalid_box_fails_before_submit(self):
        for box in ([0, 0, 0, 1], [0.9, 0, 0.2, 1], [0.1, 0.1, float("nan"), 0.4]):
            with self.subTest(box=box), self.assertRaisesRegex(ValueError, "box"):
                self.generate(2, 7, [dict(ACTORS[0], box=box)])
        self.assertEqual(self.calls, [])


class ValidationTest(unittest.TestCase):
    def test_invalid_configuration_never_submits_a_graph(self):
        for actors, anchor in [
            ([], 0),
            (ACTORS * 2, 0),
            (ACTORS, 5),
            (ACTORS, -1),
            ([ACTORS[0], dict(ACTORS[1], slot="red")], 0),
            ([ACTORS[0], dict(ACTORS[1], id="blue")], 0),
        ]:
            with self.subTest(actors=actors, anchor=anchor), self.assertRaises(ValueError):
                track(Path("unused"), actors, anchor, 5, Path("."), "input", self.fail, "unused")
