"""Exercise the history trial without inference, codecs, or private media."""

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from shortcast.graph import build_graph
from shortcast.history import main, prepare_history
from shortcast.media import digest, dump, load
from shortcast.pipeline import inspect_job, render
from shortcast.planning import windows


class HistoryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name) / "old"
        self.out = self.base.with_name("trial")
        files = self.base / "files"
        files.mkdir(parents=True)
        for name in ("drive.mp4", "ids.mkv", "actor.png", "id.png", "vision.png"):
            (files / name).write_bytes(name.encode())
        self.assets = {p.name: digest(p) for p in files.iterdir()}
        (files / "unused.png").write_bytes(b"unused")
        for name in ("result.mp4", "final.mp4", "graph.json", "submission.json", "quality.json"):
            (self.base / name).write_bytes(b"old")
        self.visibility = {"events": [], "appearances": {"blue": [{"gaps": []}]}}
        self.motion = [1.0] * 449
        self.m = self.manifest(450)
        dump(self.base / "manifest.json", self.m)
        for mock in (
            patch("shortcast.pipeline.check_clip"),
            patch(
                "shortcast.history._measure",
                return_value=(self.visibility, self.motion, (384, 211)),
            ),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def manifest(self, n):
        refs = [dict(image="actor.png", mask="id.png", vision_image="vision.png")]
        return dict(
            version=1,
            long_video=True,
            strategy="single",
            source=dict(start=17),
            seed=9216,
            steps=6,
            frames=n,
            padded=n + (1 - n) % 4,
            width=640,
            height=352,
            fps=15,
            actors=[dict(id="blue", slot="red", visible=[[0, n]], candidate=32)],
            events=[dict(start=75, end=88, text="wave")],
            warnings=["original warning"],
            windows=[
                dict(start=s, length=length, overlap=h, refs=refs, prompt=f"window {i}")
                for i, (s, length, h) in enumerate(windows(n, long_video=True))
            ],
            assets=self.assets,
        )

    def test_peak_weights_cut_and_neighborhood_and_keeps_everything_else(self):
        self.motion[80] = 15.0
        self.motion[228:235] = [10.0] * 7
        result = prepare_history(self.base, self.out, mode="peak")
        self.assertEqual(result["history_trial"]["changed"], [233])
        self.assertEqual(result["history_trial"]["eligible"][0], {"cut": 81, "score": 9.0})
        self.assertEqual(inspect_job(self.out), result)
        for key in self.m.keys() - {"windows", "warnings"}:
            self.assertEqual(result[key], self.m[key])
        self.assertIn("original warning", result["warnings"])
        expected = self.m["windows"].copy()
        expected[3] = dict(expected[3], start=232, length=77, overlap=1)
        self.assertEqual(result["windows"], expected)
        self.assertEqual(load(self.base / "manifest.json"), self.m)
        self.assertEqual((self.base / "result.mp4").read_bytes(), b"old")
        self.assertEqual(
            {p.name for p in self.out.iterdir()},
            {"files", "prompt.json", "manifest.json", "review.html"},
        )
        self.assertEqual({p.name for p in (self.out / "files").iterdir()}, set(self.assets))
        self.assertIn("F233", (self.out / "review.html").read_text(encoding="utf8"))
        engine = Mock()
        with redirect_stdout(io.StringIO()):
            render(self.out, engine, check=True)
        engine.check.assert_called_once_with(load(self.out / "prompt.json")["prompt"])
        engine.run_graph.assert_not_called()

    def test_fixed_preserves_history_and_vision_and_drops_unused_assets(self):
        for i, data in [(1, b"actor.png"), (2, b"different")]:
            name = f"actor{i}.png"
            f = self.base / "files" / name
            f.write_bytes(data)
            self.m["assets"][name] = digest(f)
            ref = self.m["windows"][i]["refs"][0]
            self.m["windows"][i]["refs"] = [dict(ref, image=name)]
        dump(self.base / "manifest.json", self.m)
        with redirect_stdout(io.StringIO()):
            main([str(self.base), str(self.out), "--mode", "fixed"])
        result = inspect_job(self.out)
        self.assertEqual(result["history_trial"], dict(mode="fixed", changed=[157]))
        self.assertEqual(
            set(result["assets"]), {"drive.mp4", "ids.mkv", "actor.png", "id.png", "vision.png"}
        )
        self.assertEqual(
            result["windows"],
            [dict(w, refs=self.m["windows"][0]["refs"]) for w in self.m["windows"]],
        )
        self.assertEqual(load(self.base / "manifest.json"), self.m)

    def test_fixed_rejects_noop_protection_interrupted_presence_and_multiple_refs(self):
        with self.assertRaisesRegex(ValueError, "same reference"):
            prepare_history(self.base, self.out, mode="fixed")
        with self.assertRaisesRegex(ValueError, "protect"):
            prepare_history(self.base, self.out, mode="fixed", protected=[(81, 90)])
        self.m["actors"][0]["visible"] = [[1, 450]]
        dump(self.base / "manifest.json", self.m)
        with self.assertRaisesRegex(ValueError, "continuously"):
            prepare_history(self.base, self.out, mode="fixed")
        self.m["actors"][0]["visible"] = [[0, 450]]
        self.m["windows"][1]["refs"] *= 2
        dump(self.base / "manifest.json", self.m)
        with self.assertRaisesRegex(ValueError, "single reference"):
            prepare_history(self.base, self.out, mode="fixed")
        self.assertFalse(self.out.exists())

    def test_last_retains_all_output_intervals_seeds_and_padding(self):
        result = prepare_history(self.base, self.out, mode="last")
        self.assertEqual(result["history_trial"]["changed"], [81, 157, 233, 309, 385])
        graph = build_graph(result, "run", "run")
        conditions = [n["inputs"] for n in graph.values() if n["class_type"] == "WanSCAILToVideo"]
        seeds = [
            n["inputs"]["noise_seed"] for n in graph.values() if n["class_type"] == "SamplerCustom"
        ]
        self.assertEqual(seeds, list(range(9216, 9222)))
        self.assertNotIn("previous_frames", conditions[0])
        for i, (w, cond) in enumerate(zip(result["windows"], conditions, strict=True)):
            old = self.m["windows"][i]
            self.assertEqual(w["start"] + w["length"], old["start"] + old["length"])
            self.assertEqual(w["start"] + w["overlap"], old["start"] + old["overlap"])
            self.assertEqual(cond["video_frame_offset"], w["start"] + w["overlap"])
            if i:
                prev = graph[cond["previous_frames"][0]]["inputs"]
                self.assertEqual(prev["batch_index"], result["windows"][i - 1]["length"] - 1)
                self.assertEqual((prev["length"], cond["previous_frame_count"]), (1, 1))

    def test_protected_gaps_transition_and_missing_pair_preserve_five(self):
        self.visibility["events"] = [dict(type="present", frame=0), dict(type="exit", frame=159)]
        self.visibility["appearances"]["blue"][0]["gaps"] = [[228, 229]]
        self.motion[311] = None
        with redirect_stdout(io.StringIO()):
            main(
                [
                    str(self.base),
                    str(self.out),
                    "--mode",
                    "last",
                    "--protect",
                    "75:76",
                    "84:85",
                    "--protect",
                    "380:381",
                ]
            )
        result = inspect_job(self.out)
        self.assertEqual(result["history_trial"]["changed"], [81])
        self.assertEqual(result["windows"][2:], self.m["windows"][2:])
        self.assertIn([311, 313], result["history_trial"]["protected"])

    def test_peak_skips_protected_max_and_breaks_ties_early(self):
        self.motion[80] = 220
        result = prepare_history(self.base, self.out, mode="peak", protected=[(83, 84)])
        self.assertEqual(result["history_trial"]["changed"], [157])

    def test_too_few_real_tail_frames_stay_on_five(self):
        # F157 is the last real frame. Neither padded frame may affect motion.
        m = self.manifest(158)
        for w, part in zip(m["windows"], [(0, 81, 0), (76, 81, 5), (152, 9, 5)], strict=True):
            w["start"], w["length"], w["overlap"] = part
        dump(self.base / "manifest.json", m)
        del self.motion[157:]
        trial = prepare_history(self.base, self.out, mode="last")
        self.assertEqual(trial["history_trial"]["changed"], [81])
        self.assertEqual(trial["windows"][-1], m["windows"][-1])

    def test_reject_invalid_or_empty_trials(self):
        for spans in ([(0, 450)], [(-1, 3)], [(2, 2)], [(1, 451)]):
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                prepare_history(self.base, self.out, mode="last", protected=spans)
        for extra in ([], ["--mode", "invalid"], ["--mode", "peak", "--protect", "1:2:3"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main([str(self.base), str(self.out), *extra])
        for m in (
            self.manifest(150),
            dict(self.m, carry_history=False),
            dict(self.m, padded=457),
            dict(self.m, seed=2**64),
            dict(self.m, long_video=False),
        ):
            dump(self.base / "manifest.json", m)
            with self.assertRaises(ValueError):
                prepare_history(self.base, self.out, mode="peak")
        self.m["windows"][1].update(start=80, length=77, overlap=1)
        dump(self.base / "manifest.json", self.m)
        with self.assertRaisesRegex(ValueError, "five history"):
            prepare_history(self.base, self.out, mode="peak")
        self.assertFalse(self.out.exists())

    def test_refuse_overwrite_nested_output_and_tampered_source(self):
        with self.assertRaises(FileExistsError):
            prepare_history(self.base, self.base, mode="last")
        with self.assertRaises(ValueError):
            prepare_history(self.base, self.base / "inside", mode="last")
        (self.base / "files" / "vision.png").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            prepare_history(self.base, self.out, mode="peak")
        self.assertFalse(self.out.exists())

    def test_cleanup_on_failure(self):
        with (
            patch("shortcast.history.report", side_effect=OSError("interrupted")),
            self.assertRaises(OSError),
        ):
            prepare_history(self.base, self.out, mode="peak")
        self.assertEqual(list(self.base.parent.iterdir()), [self.base])


if __name__ == "__main__":
    unittest.main()
