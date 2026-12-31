"""ComfyUI protocol tests using temporary files and mocked HTTP responses."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from shortcast.engine import Engine


def history(completed=True, status="success", filename="shot_00001_.mp4"):
    return {
        "p01": {
            "status": {"completed": completed, "status_str": status},
            "outputs": {
                "1": {"images": [{"type": "input", "filename": "drive.mp4"}]},
                "3": {"images": [{"type": "output", "subfolder": "renders", "filename": filename}]},
            },
        }
    }


class EngineTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "input").mkdir()
        (root / "input" / "drive.mp4").write_bytes(b"test input")
        (root / "output" / "renders").mkdir(parents=True)
        self.engine = Engine(root, port=8012, timeout=10)
        self.graph = {
            "1": {"class_type": "LoadVideo", "inputs": {"file": "drive.mp4"}},
            "2": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "sam.safetensors"},
            },
            "3": {
                "class_type": "SaveVideo",
                "inputs": {
                    "filename_prefix": "renders/shot",
                    "format": "mp4",
                    "format.codec": "h264",
                },
            },
        }
        self.catalog = {
            "LoadVideo": {},
            "SaveVideo": {},
            "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["sam.safetensors"]]}}},
        }
        self.submit = {"prompt_id": "p01", "node_errors": {}}
        self.output = self.engine.output / "renders" / "shot_00001_.mp4"
        self.output.write_bytes(b"fake video")
        connection = patch("shortcast.engine.HTTPConnection")
        self.http = connection.start()
        self.addCleanup(connection.stop)

    def replies(self, *replies):
        self.http.return_value.getresponse.side_effect = [
            Mock(status=200, read=Mock(return_value=json.dumps(r).encode())) for r in replies
        ]

    @patch("shortcast.engine.time.sleep")
    @patch("shortcast.engine.cv2.VideoCapture")
    def test_poll_and_return_savevideo_only(self, capture, sleep):
        self.replies(self.catalog, self.submit, {}, history())
        capture.return_value.get.return_value = int.from_bytes(b"avc1", "little")
        capture.return_value.read.return_value = (True, None)
        self.assertEqual(self.engine.run_graph(self.graph), self.output)
        self.assertEqual(self.http.call_args.args, ("127.0.0.1", 8012))
        calls = self.http.return_value.request.call_args_list
        self.assertEqual(
            [call.args for call in calls],
            [
                ("GET", "/object_info"),
                ("POST", "/prompt"),
                ("GET", "/history/p01"),
                ("GET", "/history/p01"),
            ],
        )
        self.assertEqual(json.loads(calls[1].kwargs["body"]), {"prompt": self.graph})
        capture.return_value.release.assert_called_once()
        sleep.assert_called_once()

    def test_preflight_node_and_model(self):
        self.replies({}, self.catalog)
        with self.assertRaisesRegex(RuntimeError, "Missing ComfyUI nodes"):
            self.engine.run_graph(self.graph)
        self.graph["2"]["inputs"]["ckpt_name"] = "absent.safetensors"
        with self.assertRaisesRegex(RuntimeError, "absent.safetensors"):
            self.engine.run_graph(self.graph)
        self.assertTrue(
            all(c.args[0] == "GET" for c in self.http.return_value.request.call_args_list)
        )

    def test_refuse_invalid_input_and_save_paths(self):
        for key, field, value in (
            ("1", "file", "../other.mp4"),
            ("1", "file", "missing.mp4"),
            ("3", "filename_prefix", "../shot"),
            ("3", "format.codec", "vp9"),
        ):
            with self.subTest(field=field), patch.dict(self.graph[key]["inputs"], {field: value}):
                with self.assertRaises(ValueError):
                    self.engine.run_graph(self.graph)
        self.http.assert_not_called()

    def test_incomplete_missing_ambiguous_or_escaped_output(self):
        duplicate = history()
        duplicate["p01"]["outputs"]["3"]["images"] *= 2
        for reply in (
            history(False),
            history(filename="../elsewhere.mp4"),
            duplicate,
            history(filename="missing.mp4"),
        ):
            with self.subTest(reply=reply):
                self.replies(self.catalog, self.submit, reply)
                with self.assertRaisesRegex(RuntimeError, "p01"):
                    self.engine.run_graph(self.graph)

    @patch("shortcast.engine.cv2.VideoCapture")
    def test_invalid_codec(self, capture):
        self.replies(self.catalog, self.submit, history())
        capture.return_value.get.return_value = int.from_bytes(b"vp09", "little")
        with self.assertRaisesRegex(RuntimeError, "p01.*H.264"):
            self.engine.run_graph(self.graph)
        capture.return_value.release.assert_called_once()

    def test_failed_prompt_not_resubmitted(self):
        failure = history(completed=False, status="error")
        failure["p01"]["status"]["messages"] = [
            [
                "execution_error",
                {"node_type": "SamplerCustom", "exception_message": "out of memory"},
            ]
        ]
        self.replies(self.catalog, self.submit, failure)
        with self.assertRaisesRegex(RuntimeError, "p01.*SamplerCustom.*out of memory"):
            self.engine.run_graph(self.graph)
        self.assertEqual(self.http.return_value.request.call_count, 3)

    @patch("shortcast.engine.time.sleep")
    @patch("shortcast.engine.time.monotonic", side_effect=[0, 0, 11])
    def test_timeout_not_resubmitted(self, monotonic, sleep):
        self.replies(self.catalog, self.submit, {})
        with self.assertRaisesRegex(TimeoutError, "p01"):
            self.engine.run_graph(self.graph)
        self.assertEqual(self.http.return_value.request.call_count, 3)


if __name__ == "__main__":
    unittest.main()
