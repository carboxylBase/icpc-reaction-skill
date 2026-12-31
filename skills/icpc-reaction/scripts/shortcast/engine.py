"""Synchronous client for trusted graphs on the local ComfyUI instance."""

import json
import time
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from urllib.parse import quote

import cv2

_MODEL_FIELDS = {
    "UNETLoader": "unet_name",
    "LoraLoaderModelOnly": "lora_name",
    "VAELoader": "vae_name",
    "CLIPLoader": "clip_name",
    "CLIPVisionLoader": "clip_name",
    "CheckpointLoaderSimple": "ckpt_name",
}


def _inside(directory, name):
    if not isinstance(name, str) or not name.strip() or ":" in name:
        raise ValueError(f"Invalid relative path {name!r}")
    relative = Path(name.replace("\\", "/"))
    result = (directory / relative).resolve()
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or result == directory
        or not result.is_relative_to(directory)
    ):
        raise ValueError(f"Path outside {directory}: {name}")
    return result


def _verify_video(path):
    if path.suffix.lower() != ".mp4" or not path.is_file() or not path.stat().st_size:
        raise RuntimeError(f"Missing or empty MP4 output: {path}")
    cap = cv2.VideoCapture(str(path))
    try:
        codec = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").lower()
        if codec not in (b"avc1", b"avc3", b"h264", b"x264") or not cap.read()[0]:
            raise RuntimeError(f"Expected a decodable H.264 video, got {codec!r} at {path}")
    finally:
        cap.release()


class Engine:
    def __init__(self, root: Path, port: int = 8188, timeout: int = 1800):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise ValueError(f"Not a ComfyUI directory: {self.root}")
        if not 1 <= port <= 65535 or timeout <= 0:
            raise ValueError("Invalid local ComfyUI port or timeout")
        self.input = _inside(self.root, "input")
        self.output = _inside(self.root, "output")
        self.port = port
        self.timeout = timeout

    def _request(self, endpoint, body=None, *, timeout=30):
        # A direct connection never uses environment proxies or follows redirects.
        conn = HTTPConnection("127.0.0.1", self.port, timeout=min(timeout, self.timeout))
        try:
            data = None if body is None else json.dumps(body, allow_nan=False).encode("utf-8")
            conn.request(
                "GET" if data is None else "POST",
                endpoint,
                body=data,
                headers={"Content-Type": "application/json"},
            )
            response = conn.getresponse()
            payload = response.read()
            if response.status != 200:
                raise RuntimeError(
                    f"{endpoint} HTTP {response.status}: {payload[:500].decode('utf-8', 'replace')}"
                )
            result = json.loads(payload)
            if not isinstance(result, dict):
                raise RuntimeError(f"Invalid ComfyUI response to {endpoint}")
            return result
        except (OSError, HTTPException, json.JSONDecodeError) as exc:
            raise RuntimeError(f"ComfyUI 127.0.0.1:{self.port}{endpoint}: {exc}") from exc
        finally:
            conn.close()

    def check(self, graph: dict):
        """Check classes and model choices advertised by the actual server."""
        catalog = self._request("/object_info")
        missing = {node["class_type"] for node in graph.values()} - catalog.keys()
        if missing:
            raise RuntimeError(f"Missing ComfyUI nodes: {sorted(missing)}")
        for node in graph.values():
            kind = node["class_type"]
            field = _MODEL_FIELDS.get(kind)
            if not field:
                continue
            value = node["inputs"][field]
            spec = catalog[kind]["input"]["required"][field]
            choices = spec[0] if isinstance(spec[0], list) else spec[1]["options"]
            if value not in choices:
                match = next((v for v in choices if v.replace("\\", "/") == value), None)
                if match is None:
                    raise RuntimeError(f"Missing ComfyUI model for {kind}: {value}")
                node["inputs"][field] = match

    def _validate_files(self, graph):
        targets = [key for key, node in graph.items() if node["class_type"] == "SaveVideo"]
        if len(targets) != 1:
            raise ValueError("Expected exactly one SaveVideo node")
        save = graph[targets[0]]["inputs"]
        if save.get("format") != "mp4" or save.get("format.codec") != "h264":
            raise ValueError("SaveVideo must use MP4 and H.264")
        _inside(self.output, save["filename_prefix"])
        for node in graph.values():
            field = {"LoadImage": "image", "LoadVideo": "file"}.get(node["class_type"])
            if field:
                path = _inside(self.input, node["inputs"][field])
                if not path.is_file() or not path.stat().st_size:
                    raise ValueError(f"Missing or empty ComfyUI input: {path}")
        return targets[0]

    def _result(self, record, target):
        status = record.get("status") or {}
        if status.get("status_str") != "success" or status.get("completed") is not True:
            for event, detail in reversed(status.get("messages", [])):
                if event == "execution_error":
                    raise RuntimeError(
                        f"{detail.get('node_type')}: {str(detail.get('exception_message'))[:500]}"
                    )
            raise RuntimeError(f"Execution incomplete ({status.get('status_str')})")
        # LoadVideo also publishes previews. Only the final SaveVideo counts.
        saved = record.get("outputs", {}).get(target, {}).get("images", [])
        if len(saved) != 1 or saved[0].get("type") != "output":
            raise RuntimeError("Expected exactly one SaveVideo output")
        item = saved[0]
        folder = item.get("subfolder") or ""
        directory = _inside(self.output, folder) if folder else self.output
        path = _inside(directory, item["filename"])
        _verify_video(path)
        return path

    def run_graph(self, graph: dict, *, before_submit=None, on_submitted=None) -> Path:
        """Submit once. A timeout leaves the original job alone for inspection."""
        target = self._validate_files(graph)
        self.check(graph)
        if before_submit:
            before_submit()
        start = time.monotonic()
        try:
            reply = self._request("/prompt", {"prompt": graph})
        except RuntimeError as exc:
            raise RuntimeError(
                f"Submission failed, prompt ID unknown. Check queue before retry: {exc}"
            ) from exc
        pid = reply.get("prompt_id")
        if not pid or reply.get("node_errors"):
            raise RuntimeError(f"ComfyUI prompt {pid}: {str(reply.get('node_errors'))[:500]}")
        print(f"ComfyUI prompt {pid} submitted", flush=True)
        if on_submitted:
            on_submitted(pid)
        endpoint = "/history/" + quote(str(pid), safe="")
        try:
            while True:
                left = self.timeout - (time.monotonic() - start)
                if left <= 0:
                    raise TimeoutError(
                        f"ComfyUI prompt {pid} exceeded {self.timeout}s. "
                        "Check history before retrying. The job may still be running."
                    )
                record = self._request(endpoint, timeout=min(left, 30)).get(pid)
                if record is not None:
                    result = self._result(record, target)
                    print(
                        f"ComfyUI prompt {pid} finished in {time.monotonic() - start:.1f}s: "
                        f"{result.name}",
                        flush=True,
                    )
                    return result
                time.sleep(min(1, left))
        except TimeoutError:
            raise
        except (RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise RuntimeError(f"ComfyUI prompt {pid}: {exc}") from exc
