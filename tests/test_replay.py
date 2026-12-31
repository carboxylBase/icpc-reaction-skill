import unittest

from shortcast.replay import replay_graph


def fixture():
    return dict(
        width=640,
        height=352,
        long_video=True,
        fps=15,
        frames=450,
        steps=6,
        seed=9216,
        windows=[
            dict(
                start=index * 76,
                length=length,
                overlap=5 if index else 0,
                prompt=f"window {index}",
                refs=[dict(image=f"w{index}.png", mask=f"w{index}_id.png")],
            )
            for index, length in enumerate([81] * 5 + [73])
        ],
    )


class ReplayTests(unittest.TestCase):
    def test_local_drive_seed_history_and_trim(self):
        original = fixture()
        for index in [1, 3, 5]:
            graph = replay_graph(original, index, "run", "out", history="last.mkv", drive="new.mkv")

            def only(name, nodes=graph):
                (args,) = (n["inputs"] for n in nodes.values() if n["class_type"] == name)
                return args

            cond = only("WanSCAILToVideo")
            self.assertEqual(cond["video_frame_offset"], cond["previous_frame_count"])
            self.assertEqual(cond["previous_frame_count"], 5)
            prev = graph[cond["previous_frames"][0]]["inputs"]["video"]
            self.assertEqual(graph[prev[0]]["inputs"]["file"], "run/last.mkv")
            self.assertEqual(only("SamplerCustom")["noise_seed"], 9216 + index)
            trim = only("ImageFromBatch")
            self.assertEqual(trim["batch_index"], 5)
            self.assertEqual(trim["length"], 65 if index == 5 else 76)
            files = {n["inputs"]["file"] for n in graph.values() if n["class_type"] == "LoadVideo"}
            self.assertEqual(files, {"run/new.mkv", "run/ids.mkv", "run/last.mkv"})
            self.assertEqual(graph[cond["positive"][0]]["inputs"]["text"], f"window {index}")
        self.assertEqual(original, fixture())

    def test_reject_unpaired_inputs(self):
        bad = fixture()
        bad["carry_history"] = False
        for spec, idx, name in [(bad, 1, "a"), (fixture(), 0, "a"), (fixture(), 3, "../a")]:
            with self.assertRaises(ValueError):
                replay_graph(spec, idx, "run", "out", history=name, drive="new.mkv")
