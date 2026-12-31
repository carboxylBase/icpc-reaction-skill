"""Check long SCAIL-2 window stitching using frame numbers in place of tensors."""

import unittest

from shortcast.graph import build_graph
from shortcast.planning import windows


def manifest(lengths, frames, overlap=5):
    windows = []
    end = 0
    for i, length in enumerate(lengths):
        history = overlap if i else 0
        start = end - history
        windows.append(
            dict(
                start=start,
                length=length,
                overlap=history,
                prompt=f"shot {i}",
                refs=[dict(image=f"w{i}.png", mask=f"w{i}_id.png")],
            )
        )
        end = start + length
    return dict(
        long_video=True,
        frames=frames,
        width=512,
        height=288,
        fps=15,
        steps=4,
        seed=7,
        windows=windows,
    )


def build(spec):
    return build_graph(spec, "run", "output")


class LongGraphTests(unittest.TestCase):
    def test_all_lengths(self):
        for n in range(5, 902):
            parts = windows(n, long_video=True)
            if n <= 150:
                self.assertEqual(parts, windows(n))
            end = 0
            for s, length, history in parts:
                self.assertEqual(history, 5 if end else 0)
                self.assertEqual(s + history, end)
                self.assertLessEqual(length, 81)
                self.assertEqual(length % 4, 1)
                self.assertGreater(min(n, s + length), end)
                end = s + length
            self.assertIn(end - n, range(4))
        for n, enabled in [(151, False), (902, True), (450, "yes")]:
            with self.assertRaises(ValueError):
                windows(n, long_video=enabled)

    def test_450_matched_ablation(self):
        parts = windows(450, long_video=True)
        self.assertEqual([s + h for s, _, h in parts], [0, 81, 157, 233, 309, 385])
        spec = manifest([length for _, length, _ in parts], 450)
        independent = build(dict(spec, carry_history=False))
        conditions = [
            node["inputs"]
            for node in independent.values()
            if node["class_type"] == "WanSCAILToVideo"
        ]
        self.assertEqual([c["video_frame_offset"] for c in conditions], [s for s, _, _ in parts])
        self.assertTrue(all("previous_frames" not in c for c in conditions))
        for invalid in [0, "false", None]:
            with self.assertRaises(ValueError):
                build(dict(spec, carry_history=invalid))
        with self.assertRaises(ValueError):
            build(dict(manifest([81], 81), carry_history=False, long_video=False))

    def test_local_anchors_global_offsets_and_trim(self):
        for lengths, frames in [([81, 61, 77, 41], 242), ([81] * 11 + [65], 901)]:
            with self.subTest(frames=frames):
                graph = build(manifest(lengths, frames))
                batches = {}
                previous = None
                end = 0
                for key, node in graph.items():
                    kind, args = node["class_type"], node["inputs"]
                    if kind == "WanSCAILToVideo":
                        self.assertEqual(args["video_frame_offset"], end)
                        if previous is None:
                            self.assertNotIn("previous_frames", args)
                            start = 0
                        else:
                            self.assertEqual(args["previous_frame_count"], 5)
                            anchor = args["previous_frames"][0]
                            self.assertEqual(graph[anchor]["inputs"]["image"], [previous, 0])
                            start = end - 5
                            self.assertEqual(batches[anchor], list(range(start, end)))
                        end = start + args["length"]
                        batches[key] = list(range(start, end))
                    elif kind == "VAEDecode":
                        sample = graph[args["samples"][0]]["inputs"]
                        batches[key] = batches[sample["positive"][0]]
                        previous = key
                    elif kind == "ImageFromBatch":
                        i = args["batch_index"]
                        batches[key] = batches[args["image"][0]][i : i + args["length"]]
                    elif kind == "ImageBatch":
                        batches[key] = batches[args["image1"][0]] + batches[args["image2"][0]]
                (video,) = [n["inputs"] for n in graph.values() if n["class_type"] == "CreateVideo"]
                self.assertEqual(batches[video["images"][0]], list(range(frames)))

    def test_global_vision_keeps_window_references(self):
        spec = manifest([81, 77, 65], 210)
        for window in spec["windows"]:
            window["refs"][0]["vision_image"] = "global.png"
        graph = build(spec)

        def image_path(link):
            source = graph[link[0]]["inputs"]["image"]
            return graph[source[0]]["inputs"]["image"]

        conditions = [n["inputs"] for n in graph.values() if n["class_type"] == "WanSCAILToVideo"]
        self.assertEqual(len(conditions), 3)
        for i, args in enumerate(conditions):
            vision = graph[args["clip_vision_output"][0]]["inputs"]
            self.assertEqual(image_path(vision["image"]), "run/global.png")
            self.assertEqual(image_path(args["reference_image"]), f"run/w{i}.png")
            self.assertEqual(image_path(args["reference_image_mask"]), f"run/w{i}_id.png")

    def test_explicit_opt_in_and_legacy_limit(self):
        spec = manifest([61, 61, 37], 149)
        build(spec)
        del spec["long_video"]
        with self.assertRaises(ValueError):
            build(spec)
        for flag in (False, 1, "true"):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                build(dict(spec, long_video=flag))
        legacy = manifest([81, 81], 162, overlap=0)
        del legacy["long_video"]
        build(legacy)

    def test_limits_and_undersized_previous_window(self):
        for spec in [manifest([], 1), manifest([85], 85), manifest([81] * 11 + [69], 902)]:
            with self.subTest(frames=spec["frames"]), self.assertRaises(ValueError):
                build(spec)
        spec = manifest([81, 9, 17], 89)
        spec["windows"][-1].update(start=72, overlap=13)
        with self.assertRaisesRegex(ValueError, "overlap"):
            build(spec)


if __name__ == "__main__":
    unittest.main()
