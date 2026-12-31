"""Offline integration with real video and audio. No ComfyUI or GPU needed."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from shortcast.media import binary, digest, dump, ff, load, probe, write_ids
from shortcast.pair import pilot, validate
from shortcast.pipeline import import_video, inspect_job, prepare, render
from shortcast.planning import windows


def ffmpeg_present():
    try:
        return bool(binary())
    except ValueError:
        return False


class OfflineEngine:
    """Use an existing video fixture as output to exercise the submission boundary."""

    def __init__(self, folder, result=None):
        self.input = folder
        self.result = result
        self.calls = 0

    def check(self, graph):
        assert any(node["class_type"] == "WanSCAILToVideo" for node in graph.values())

    def run_graph(self, graph, *, before_submit, on_submitted):
        self.check(graph)
        before_submit()
        on_submitted("test-task")
        self.calls += 1
        for node in graph.values():
            path_key = {"LoadVideo": "file", "LoadImage": "image"}.get(node["class_type"])
            if path_key:
                assert (self.input / node["inputs"][path_key]).is_file()
        if self.result is None:
            raise TimeoutError("unknown outcome")
        return self.result


class WindowTests(unittest.TestCase):
    def test_all_lengths(self):
        for n in range(5, 151):
            end = 0
            for start, count, overlap in windows(n):
                self.assertEqual(start + overlap, end)
                self.assertEqual(count % 4, 1)
                self.assertLessEqual(count, 81)
                end = start + count
            self.assertIn(end - n, range(4))
        for bad in [4, 151]:
            with self.assertRaises(ValueError):
                windows(bad)


@unittest.skipUnless(ffmpeg_present(), "FFmpeg required")
class ShotTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        d = self.d = Path(temp.name)
        self.src = d / "original.mp4"
        ff(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x128:rate=30",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440",
            "-t",
            1,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            self.src,
        )
        ids = np.full((15, 64, 80, 3), 255, np.uint8)
        ids[:, 15:50, 12:28] = [0, 0, 255]
        ids[5:, 16:51, 55:66] = [0, 255, 0]
        ids[10:, 16:51, 53:69] = [0, 255, 0]
        write_ids(d / "labels.mkv", ids, len(ids))
        for role, color in (("left", (0, 0, 255)), ("right", (255, 0, 0))):
            ref = np.zeros((100, 70, 4), np.uint8)
            ref[10:90, 10:60] = [*color, 255]
            cv.imencode(".png", ref)[1].tofile(d / f"{role}.png")
        self.c = dict(
            source="original.mp4",
            mask="labels.mkv",
            width=160,
            height=128,
            seed=44,
            actors=[
                dict(id="left", slot="red", color="#ff0000", reference="left.png"),
                dict(id="right", slot="green", color="#0000ff", reference="right.png"),
            ],
        )
        self.cfg = d / "sample.json"
        dump(self.cfg, self.c)
        self.job = d / "auto"

    def test_late_actor_and_paired_layout(self):
        m = prepare(self.cfg, self.job)
        self.assertEqual(m["actors"][1]["visible"], [[5, 15]])
        self.assertEqual(m["padded"], 17)
        first, second = m["windows"][0]["refs"]
        self.assertEqual(list(first["placement"]), ["left"])
        self.assertGreaterEqual(second["placement"]["right"]["frame"], 10)
        self.assertEqual(probe(self.job / "tracks.mp4")[3], 15)
        self.c.update(strategy="single")
        dump(self.cfg, self.c)
        a = prepare(self.cfg, self.d / "single")
        for filename in ("ids.mkv", "drive.mp4"):
            self.assertEqual(a["assets"][filename], m["assets"][filename])
        for suffix in (".png", "_id.png"):
            self.assertEqual(a["assets"]["w0_main" + suffix], m["assets"]["w0_extra" + suffix])
        self.assertEqual(a["windows"][0]["prompt"], m["windows"][0]["prompt"])
        self.assertNotIn("w0_extra.png", a["assets"])
        with self.assertRaises(FileExistsError):
            prepare(self.cfg, self.job)
        (self.job / "files" / "w0_main.png").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            inspect_job(self.job)

    def test_replay_audio_and_safe_render(self):
        prepare(self.cfg, self.job)
        v = self.d / "result.mp4"
        ff("-i", self.src, "-an", "-vf", "fps=15", "-c:v", "libx264", v)
        review = import_video(self.job, v, src=self.src, replay=True)
        self.assertEqual(review["mode"], "replay")
        page = (self.job / "review.html").read_text(encoding="utf8")
        self.assertIn("历史回放", page)
        self.assertEqual(probe(self.job / "final.mp4"), probe(self.src))

        def audio(f):
            return ff("-i", f, "-map", "0:a:0", "-c", "copy", "-f", "hash", "-hash", "sha256", "-")

        self.assertEqual(audio(self.src), audio(self.job / "final.mp4"))
        engine = OfflineEngine(self.d / "input", v)
        with self.assertRaises(FileExistsError):
            render(self.job, engine)
        self.assertEqual(engine.calls, 0)
        target = self.d / "new"
        prepare(self.cfg, target)
        render(target, engine, check=True)
        self.assertFalse((target / "submission.json").exists())
        render(target, engine)
        self.assertEqual(digest(target / "result.mp4"), digest(v))
        self.assertEqual(load(target / "quality.json")["mode"], "render")
        self.assertEqual(engine.calls, 1)
        with self.assertRaises(FileExistsError):
            render(target, engine)
        self.assertEqual(engine.calls, 1)

    def test_timeout_no_duplicate_and_offset(self):
        self.c.update(start=4, frames=9)
        dump(self.cfg, self.c)
        m = prepare(self.cfg, self.job)
        self.assertEqual(m["actors"][1]["visible"], [[1, 9]])
        engine = OfflineEngine(self.d / "input")
        with self.assertRaises(TimeoutError):
            render(self.job, engine)
        with self.assertRaises(FileExistsError):
            render(self.job, engine)
        self.assertEqual(engine.calls, 1)
        self.assertTrue((self.job / "submission.json").is_file())
        self.assertEqual(load(self.job / "submission.json")["prompt_id"], "test-task")
        import_video(self.job, self.job / "files" / "drive.mp4", src=self.src)
        self.assertEqual(probe(self.job / "final.mp4")[-1], 18)

    def test_paired_comparison_resume_without_resubmission(self):
        dual = self.job
        single = self.d / "A"
        self.c.update(frames=13)
        dump(self.cfg, self.c)
        prepare(self.cfg, dual)
        self.c.update(strategy="single")
        dump(self.cfg, self.c)
        prepare(self.cfg, single)
        engine = OfflineEngine(self.d / "input", dual / "files" / "drive.mp4")
        results = pilot(single, dual, engine)
        self.assertEqual(engine.calls, 2)
        self.assertEqual([r["strategy"] for r in results], ["single", "auto"])
        self.assertEqual(pilot(single, dual, engine), results)
        self.assertEqual(engine.calls, 2)
        manifest = load(dual / "manifest.json")
        manifest["seed"] += 1
        dump(dual / "manifest.json", manifest)
        with self.assertRaises(ValueError):
            validate(single, dual)

    def test_fail_before_any_submission(self):
        engine = OfflineEngine(self.d / "input")
        self.c.pop("mask")
        for a in self.c["actors"]:
            a["box"] = [0, 0, 0.25, 0.35]
        for cfg in [dict(anchor=-1), dict(anchor=2, steps=51), dict(anchor=2, strategy="broken")]:
            dump(self.cfg, self.c | cfg)
            with self.assertRaises(ValueError):
                prepare(self.cfg, self.job, engine)
            self.assertFalse(self.job.exists())
        self.assertEqual(engine.calls, 0)
