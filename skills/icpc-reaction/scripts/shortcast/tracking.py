"""Optional bidirectional SAM3 tracking for one short, continuous shot."""

import math
import subprocess
import warnings
from pathlib import Path, PurePosixPath
from uuid import uuid4

import cv2
import numpy as np

SAM_MODEL = "sam3.1_multiplex_fp16.safetensors"
_BGR = {"blue": (255, 0, 0), "green": (0, 255, 0), "red": (0, 0, 255)}
# SCAIL2ColoredMask assigns blue, red, then green in the initial mask batch order.
_CHANNELS = (0, 2, 1)


def _pixel_box(box, width, height):
    if (
        not isinstance(box, (tuple, list))
        or len(box) != 4
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)
    ):
        raise ValueError("box must contain four finite numbers [x, y, w, h]")
    x, y, w, h = box
    if min(x, y) < 0 or min(w, h) <= 0 or max(x + w, y + h) > 1 + 1e-9:
        raise ValueError("box must be a positive rectangle within the normalized frame")
    left = min(width - 1, round(x * width))
    top = min(height - 1, round(y * height))
    return dict(
        x=left,
        y=top,
        width=max(1, round((x + w) * width) - left),
        height=max(1, round((y + h) * height) - top),
    )


def _graph(filename, boxes):
    graph = {}

    def add(kind, **inputs):
        key = str(len(graph) + 1)
        graph[key] = dict(class_type=kind, inputs=inputs)
        return [key, 0]

    images = add("GetVideoComponents", video=add("LoadVideo", file=str(filename)))
    anchor = add("ImageFromBatch", image=images, batch_index=0, length=1)
    model = add("CheckpointLoaderSimple", ckpt_name=SAM_MODEL)
    batch = None
    for box in boxes:
        mask = add(
            "SAM3_Detect",
            model=model,
            image=anchor,
            threshold=0.5,
            refine_iterations=2,
            individual_masks=False,
            bboxes=add("PrimitiveBoundingBox", **box),
        )
        image = add("MaskToImage", mask=mask)
        batch = image if batch is None else add("ImageBatch", image1=batch, image2=image)
    initial = add("ThresholdMask", value=0.5, mask=add("ImageToMask", image=batch, channel="red"))
    tracks = add(
        "SAM3_VideoTrack",
        images=images,
        model=model,
        initial_mask=initial,
        detection_threshold=0.5,
        max_objects=len(boxes),
        detect_interval=1,
    )
    masks = add(
        "SCAIL2ColoredMask",
        driving_track_data=tracks,
        object_indices="",
        sort_by="none",
        replacement_mode=True,
    )
    add(
        "SaveVideo",
        video=add("CreateVideo", images=masks, fps=15.0),
        filename_prefix=filename.stem + "_mask",
        format="mp4",
        **{"format.codec": "h264", "format.codec.encoding": "auto"},
    )
    return graph


def _check_anchor(labels, actors, previous, index, direction):
    """Compare the two independent detections before choosing the forward one."""
    for channel, actor in zip(_CHANNELS, actors):
        current = (labels == channel).astype(np.uint8)
        if not current.any():
            raise ValueError(
                f"SAM3 returned no mask for {actor['id']} at anchor {index} "
                f"({direction}). Check anchor and box."
            )
        if previous is None:
            continue
        other = (previous == channel).astype(np.uint8)
        iou = cv2.countNonZero(current & other) / cv2.countNonZero(current | other)
        if iou >= 0.25:
            continue
        # Partial detections and a couple of pixels of H.264 edge jitter can
        # have a small IoU even when they still describe the same actor.
        small, large = sorted((current, other), key=cv2.countNonZero)
        nearby = cv2.dilate(large, np.ones((5, 5), np.uint8))
        covered = cv2.countNonZero(small & nearby) / cv2.countNonZero(small)
        message = (
            f"SAM3 forward/reverse masks for {actor['id']} disagree at anchor "
            f"{index} (IoU={iou:.3f}, nearby coverage={covered:.3f}). "
            "Check the box or choose a clearer anchor."
        )
        if iou < 0.10 and covered < 0.15:
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)


def _read_masks(path, indices, output, palette, actors, previous):
    capture = cv2.VideoCapture(str(path))
    try:
        for offset, index in enumerate(indices):
            ok, image = capture.read()
            if not ok or image.shape != output.shape[1:]:
                raise ValueError(f"Incomplete or wrong-sized SAM3 output at frame {index}: {path}")
            # Recover flat identity colors after SaveVideo's H.264 chroma subsampling.
            labels = image.argmax(axis=2)
            labels[np.ptp(image, axis=2) < 75] = 3
            if offset == 0:
                direction = "reverse" if indices.step < 0 else "forward"
                _check_anchor(labels, actors, previous, index, direction)
                anchor_labels = labels
            output[index] = palette[labels]
        return anchor_labels
    finally:
        capture.release()


def track(
    drive: Path,
    actors: list[dict],
    anchor: int,
    frames: int,
    temp: Path,
    prefix: str,
    run_graph,
    ffmpeg: str,
) -> Path:
    """Return an unpadded, 15 fps FFV1 identity map in the requested slot colors.

    The zero-based anchor must show every actor. Each box is normalized xywh
    in the already-cropped drive. The caller supplies a ComfyUI input directory
    and its relative POSIX name, plus a callback returning the local SaveVideo path.
    """
    if type(frames) is not int or type(anchor) is not int or not 0 <= anchor < frames:
        raise ValueError("anchor must be a frame index in [0, frames)")
    if not 1 <= len(actors) <= 3 or any(
        not isinstance(a, dict)
        or not isinstance(a.get("id"), str)
        or not a["id"].strip()
        or a.get("slot") not in _BGR
        for a in actors
    ):
        raise ValueError("Expected 1-3 named actors with red, green or blue slots")
    if any(len({a[key] for a in actors}) != len(actors) for key in ("id", "slot")):
        raise ValueError("Actors require unique ids and unique slots")
    folder = PurePosixPath(prefix)
    if folder.is_absolute() or ".." in folder.parts or "\\" in prefix or ":" in prefix:
        raise ValueError("prefix must be relative to ComfyUI/input")

    capture = cv2.VideoCapture(str(drive))
    try:
        w, h = (int(capture.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if min(w, h) <= 0:
            raise ValueError(f"Cannot read driving video: {drive}")
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if 0 < count < frames:
            raise ValueError(f"Driving video has {count} frames, expected at least {frames}")
    finally:
        capture.release()
    width, height = (max(2, 2 * round(256 * d / max(w, h))) for d in (w, h))
    boxes = [_pixel_box(a.get("box"), width, height) for a in actors]
    palette = np.full((4, 3), 255, np.uint8)
    for channel, actor in zip(_CHANNELS, actors):
        palette[channel] = _BGR[actor["slot"]]
    output = np.empty((frames, height, width, 3), np.uint8)
    previous = None

    temp.mkdir(parents=True, exist_ok=True)
    name = "sam3_" + uuid4().hex
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n"]
    # Start both scans at the same anchor. Skip an otherwise one-frame scan
    # at endpoints, and let the forward scan own the shared frame in the middle.
    scans = []
    if anchor:
        scans.append(("reverse", range(anchor, -1, -1)))
    if anchor < frames - 1 or not anchor:
        scans.append(("forward", range(anchor, frames)))
    for direction, indices in scans:
        clip = temp / f"{name}_{direction}.mp4"
        lo, hi = sorted((indices[0], indices[-1]))
        filters = [f"trim=start_frame={lo}:end_frame={hi + 1}", f"scale={width}:{height}"]
        if direction == "reverse":
            filters.append("reverse")
        filters.append("setpts=PTS-STARTPTS")
        if len(indices) < 5:
            filters.append(f"tpad=stop_mode=clone:stop={5 - len(indices)}")
        subprocess.run(
            command
            + [
                "-i",
                str(drive),
                "-vf",
                ",".join(filters),
                "-an",
                "-r",
                "15",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "12",
                "-pix_fmt",
                "yuv420p",
                str(clip),
            ],
            check=True,
        )
        result = run_graph(_graph(folder / clip.name, boxes))
        previous = _read_masks(result, indices, output, palette, actors, previous)

    path = temp / f"{name}_ids.mkv"
    subprocess.run(
        command
        + [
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
            "ffv1",
            "-pix_fmt",
            "bgr0",
            str(path),
        ],
        input=memoryview(output).cast("B"),
        check=True,
    )
    return path
