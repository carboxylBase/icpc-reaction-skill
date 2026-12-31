"""Offline review for persistent brown patches on a light, bare-headed mascot.

The upper mask band approximates the head in a waist-up, front-facing shot.
This is a color and persistence test, not a hair classifier. Check the source
track and the flagged footage, especially if the hands also have this color.
"""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np

from .media import check_clip, digest
from .pipeline import inspect_job
from .planning import intervals
from .quality import _slot_region

_WINDOW, _SUPPORT, _LIMIT = 30, 24, 0.15
_ERODE = np.ones((7, 7), np.uint8)
_OPEN = np.ones((3, 3), np.uint8)


def _components(mask, minimum):
    stats = cv.connectedComponentsWithStats(mask, connectivity=8)[2][1:]
    return stats[(stats[:, cv.CC_STAT_WIDTH] >= minimum) & (stats[:, cv.CC_STAT_HEIGHT] >= 16)]


def upper_patch(frame, labels, slot):
    """Largest substantial brown component as a fraction of the upper ID band."""
    if slot not in ("blue", "green", "red"):
        raise ValueError("Unknown ID channel")
    if any(im.ndim != 3 or im.shape[2] != 3 or im.dtype != np.uint8 for im in (frame, labels)):
        raise ValueError("Expected BGR8 frame and labels")
    h, w = frame.shape[:2]
    if labels.shape[:2] not in ((h, w), (h // 2, w // 2)) or min(w, h) < 64:
        raise ValueError("Expected aligned full- or half-resolution labels")
    # The 8569 calibration used 640x352, a 40-pixel minimum width and
    # a 16-pixel minimum height. Preserve the aspect ratio when normalizing.
    width = round(w * 352 / h)
    minimum = max(16, round(width / 16))
    mask = cv.resize(_slot_region(labels, slot), (width, 352), interpolation=cv.INTER_NEAREST)
    rows = np.flatnonzero(np.count_nonzero(mask, axis=1) >= minimum)
    if not len(rows) or rows[0] + 88 > 352:
        return None
    top = int(rows[0])
    region = cv.erode(mask[top : top + 88], _ERODE)
    # If even a fully brown actor cannot meet the geometry threshold,
    # the observation is missing. A zero would count it as a clean frame.
    if not len(_components(cv.morphologyEx(region, cv.MORPH_OPEN, _OPEN), minimum)):
        return None
    area = cv.countNonZero(region)
    image = cv.resize(frame, (width, 352), interpolation=cv.INTER_AREA)
    hsv = cv.cvtColor(image[top : top + 88], cv.COLOR_BGR2HSV)
    brown = cv.inRange(hsv, (0, 90, 30), (25, 255, 160)) & region
    opened = cv.morphologyEx(brown, cv.MORPH_OPEN, _OPEN)
    keep = _components(opened, minimum)
    return float(keep[:, cv.CC_STAT_AREA].max() / area) if len(keep) else 0.0


def persistence(fractions):
    """Require 24 hits in 30 consecutive measurable frames. Spans are half-open."""
    values = list(fractions)
    data = np.array([0.0 if x is None else x for x in values], dtype=float)
    if (
        data.ndim != 1
        or not len(data)
        or not np.isfinite(data).all()
        or ((data < 0) | (data > 1)).any()
    ):
        raise ValueError("Expected fractions in [0, 1] or None for missing observations")
    measured = np.array([x is not None for x in values])
    hits = data >= _LIMIT
    windows = 0
    peak = None
    segments = []
    for start, end in intervals(measured):
        if end - start < _WINDOW:
            continue
        view = np.lib.stride_tricks.sliding_window_view(data[start:end], _WINDOW)
        # The 24th largest fraction is the largest threshold with sufficient support.
        k = _WINDOW - _SUPPORT
        scores = np.partition(view, k, axis=1)[:, k]
        windows += len(scores)
        best = float(scores.max())
        if peak is None or best > peak:
            peak = best
        for left, right in intervals(scores >= _LIMIT):
            lo, hi = start + left, start + right + _WINDOW - 1
            positions = np.flatnonzero(hits[lo:hi]) + lo
            first, stop = int(positions[0]), int(positions[-1]) + 1
            if segments and first < segments[-1]["span"][1]:
                # Support of two disjoint runs of positive windows can overlap.
                segment = segments[-1]
                segment["span"][1] = stop
                segment["hits"] = int(hits[segment["span"][0] : stop].sum())
            else:
                segments.append(
                    dict(
                        span=[first, stop],
                        first_confirmed_frame=lo + _WINDOW - 1,
                        hits=len(positions),
                    )
                )
    return dict(
        score=peak,
        review=bool(segments) if windows else None,
        segments=segments,
        windows=windows,
        missing=intervals(~measured),
        raw_hits=int(hits.sum()),
    )


def scan(job: Path, actor: str, video: Path | None = None):
    """Read a prepared shot and one aligned render. Never submit or edit the job."""
    manifest = inspect_job(job)
    rows = [a for a in manifest["actors"] if a["id"] == actor]
    if len(rows) != 1:
        raise ValueError("Expected exactly one matching actor ID")
    slot = rows[0]["slot"]
    n, w, h = (manifest[k] for k in ("frames", "width", "height"))
    if manifest["fps"] != 15 or not 1 <= n <= 901 or manifest["padded"] != n + (1 - n) % 4:
        raise ValueError("Expected 1–901 real frames at 15 fps and 0–3 padding frames")
    video = video if video is not None else job / "result.mp4"
    labels = job / "files" / "ids.mkv"
    check_clip(video, n, w, h)
    fractions = []
    with ExitStack() as stack:
        frames = cv.VideoCapture(str(video))
        stack.callback(frames.release)
        masks = cv.VideoCapture(str(labels))
        stack.callback(masks.release)
        for i in range(n):
            ok, frame = frames.read()
            found, ids = masks.read()
            if not ok or not found or frame.shape != (h, w, 3) or ids.shape != (h // 2, w // 2, 3):
                raise ValueError(f"Unexpected frame or labels at F{i}")
            fractions.append(upper_patch(frame, ids, slot))
        if frames.read()[0]:
            raise ValueError("Unexpected extra video frames")
    return dict(
        actor=actor,
        frames=n,
        sha256=digest(video),
        ids_sha256=digest(labels),
        **persistence(fractions),
    )


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--actor", required=True, help="Manifest actor ID, not the mask channel")
    parser.add_argument(
        "--video", type=Path, help="Aligned comparison video, defaults to result.mp4"
    )
    options = parser.parse_args(args)
    try:
        result = scan(options.job, options.actor, options.video)
    except (OSError, ValueError, TypeError, KeyError, cv.error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
