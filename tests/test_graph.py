"""Exercise the API graph without loading ComfyUI, video files or weights."""

import json
import unittest

from shortcast.graph import DEFAULT_MODELS, build_graph


def window(start=0, length=41, overlap=0, names=("main",)):
    return {
        "start": start,
        "length": length,
        "overlap": overlap,
        "prompt": f"shot {start}",
        "refs": [{"image": name + ".png", "mask": name + "_id.png"} for name in names],
    }


def manifest(*windows, frames=41, **options):
    return {
        "width": 1024,
        "height": 576,
        "fps": 15,
        "steps": 6,
        "seed": 9216,
        "frames": frames,
        "windows": list(windows) or [window()],
        **options,
    }


def inputs(graph, kind):
    return [node["inputs"] for node in graph.values() if node["class_type"] == kind]


class GraphTests(unittest.TestCase):
    def test_separate_vision_image_only_feeds_clip(self):
        spec = manifest()
        spec["windows"][0]["refs"][0]["vision_image"] = "raw.png"
        graph = self.build(spec)

        def file_for(scale):
            read = graph[scale[0]]["inputs"]["image"][0]
            return graph[read]["inputs"]["image"]

        vision = inputs(graph, "CLIPVisionEncode")[0]["image"]
        vae = inputs(graph, "WanSCAILToVideo")[0]["reference_image"]
        self.assertEqual(file_for(vision), "short/run01/raw.png")
        self.assertEqual(file_for(vae), "short/run01/main.png")
        spec["windows"][0]["refs"][0]["vision_image"] = "../raw.png"
        with self.assertRaises(ValueError):
            self.build(spec)

    def build(self, spec):
        graph = build_graph(spec, "short/run01", "video/shot")
        self.assertEqual(json.loads(json.dumps(graph)), graph)
        reachable = set()
        outputs = {"SamplerCustom": 2, "WanSCAILToVideo": 4}

        def check(key):
            if key in reachable:
                return
            for link in graph[key]["inputs"].values():
                if isinstance(link, list):
                    source, slot = link
                    self.assertIn(source, graph)
                    self.assertLess(int(source), int(key))
                    self.assertIn(slot, range(outputs.get(graph[source]["class_type"], 1)))
                    check(source)
            reachable.add(key)

        saves = [k for k, n in graph.items() if n["class_type"] == "SaveVideo"]
        self.assertEqual(len(saves), 1)
        check(saves[0])
        self.assertEqual(reachable, set(graph))
        return graph

    def test_single_window(self):
        g = self.build(manifest(frames=39))
        self.assertEqual(
            [i["file"] for i in inputs(g, "LoadVideo")],
            ["short/run01/drive.mp4", "short/run01/ids.mkv"],
        )
        (cond,) = inputs(g, "WanSCAILToVideo")
        self.assertTrue(cond["replacement_mode"])
        self.assertNotIn("previous_frames", cond)
        self.assertEqual(cond["length"], 41)
        self.assertEqual(cond["video_frame_offset"], 0)
        self.assertEqual(g[cond["pose_video_mask"][0]]["inputs"]["upscale_method"], "nearest-exact")
        self.assertEqual(inputs(g, "ImageFromBatch")[0]["length"], 39)
        self.assertEqual(inputs(g, "ImageBatch"), [])
        (create,) = inputs(g, "CreateVideo")
        self.assertNotIn("audio", create)
        self.assertEqual(create["fps"], 15)
        (save,) = inputs(g, "SaveVideo")
        self.assertEqual(
            (save["format"], save["format.codec"], save["filename_prefix"]),
            ("mp4", "h264", "video/shot"),
        )

    def test_references_stay_paired(self):
        g = self.build(manifest(window(names=("main", "pose", "detail"))))
        (cond,) = inputs(g, "WanSCAILToVideo")

        def paths(link):
            node = g[link[0]]
            args = node["inputs"]
            if node["class_type"] == "ImageBatch":
                return paths(args["image1"]) + paths(args["image2"])
            if node["class_type"] == "ImageScale":
                return paths(args["image"])
            self.assertEqual(node["class_type"], "LoadImage")
            return [args["image"]]

        expected = [f"short/run01/{name}.png" for name in ("main", "pose", "detail")]
        self.assertEqual(paths(cond["reference_image"]), expected)
        self.assertEqual(
            paths(cond["reference_image_mask"]),
            [name.replace(".png", "_id.png") for name in expected],
        )
        self.assertEqual(paths(inputs(g, "CLIPVisionEncode")[0]["image"]), expected[:1])

    def test_overlap_and_tail(self):
        for first, overlap, second, frames in [
            (81, 5, 77, 150),
            (41, 5, 41, 75),
            (41, 0, 41, 82),
            (29, 1, 17, 44),
        ]:
            with self.subTest(lengths=(first, overlap, second, frames)):
                start = first - overlap
                spec = manifest(window(length=first), window(start, second, overlap), frames=frames)
                g = self.build(spec)
                first_cond, cond = inputs(g, "WanSCAILToVideo")
                self.assertEqual(first_cond["pose_video"], cond["pose_video"])
                self.assertEqual(first_cond["pose_video_mask"], cond["pose_video_mask"])
                self.assertEqual(cond["video_frame_offset"], first)
                self.assertEqual(g[cond["positive"][0]]["inputs"]["text"], f"shot {start}")
                if overlap:
                    anchor = g[cond["previous_frames"][0]]["inputs"]
                    self.assertEqual((anchor["batch_index"], anchor["length"]), (start, overlap))
                    self.assertEqual(cond["previous_frame_count"], overlap)
                else:
                    self.assertNotIn("previous_frames", cond)
                # Simulate the node's subtraction and every crop before concatenation.
                (join,) = inputs(g, "ImageBatch")
                output = []
                for branch in ("image1", "image2"):
                    crop = g[join[branch][0]]["inputs"]
                    decoded = g[crop["image"][0]]["inputs"]
                    self.assertEqual(decoded["samples"][1], 1)
                    sampler = g[decoded["samples"][0]]["inputs"]
                    cond = g[sampler["positive"][0]]["inputs"]
                    offset = cond["video_frame_offset"]
                    if "previous_frames" in cond:
                        offset -= cond["previous_frame_count"]
                    batch = list(range(offset, offset + cond["length"]))
                    i = crop["batch_index"]
                    output.extend(batch[i : i + crop["length"]])
                self.assertEqual(output, list(range(frames)))
                self.assertEqual(
                    [s["noise_seed"] for s in inputs(g, "SamplerCustom")], [9216, 9217]
                )

    def test_old_weights_and_overrides(self):
        g = self.build(manifest(steps=4, models={"unet": "custom/model.safetensors"}))
        self.assertEqual(inputs(g, "UNETLoader")[0]["unet_name"], "custom/model.safetensors")
        self.assertEqual(inputs(g, "VAELoader")[0]["vae_name"], DEFAULT_MODELS["vae"])
        self.assertEqual(
            [i["strength_model"] for i in inputs(g, "LoraLoaderModelOnly")], [1.0, 0.8]
        )
        (shift,) = inputs(g, "ModelSamplingSD3")
        (scheduler,) = inputs(g, "BasicScheduler")
        self.assertEqual((shift["shift"], scheduler["steps"]), (5.0, 4))
        self.assertEqual(scheduler["model"], shift["model"])
        self.assertIn("int8_convrot", DEFAULT_MODELS["unet"])

    def test_invalid_manifests(self):
        for spec in (
            manifest(window(length=40)),
            manifest(frames=42),
            manifest(width=1000),
            manifest(window(names=())),
            manifest(window(names=("../bad",))),
            manifest(window(), window(37, 41, 5), frames=75),
            manifest(window(), window(36, 41, 5), frames=40),
            manifest(window(), window(37, 41, 4), frames=75),
            manifest(window(), window(), window()),
            manifest(models={"typo": "x"}),
        ):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                build_graph(spec, "run", "sample")


if __name__ == "__main__":
    unittest.main()
