"""Review a subject entering from a side. A narrow silhouette is not a diagnosis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .planning import intervals


def edge_profile(mask, *, side="left", head=(0.04, 0.21), shoulder=(0.365, 0.54)):
    """Measure the visible span from the edge in two *manually chosen* height bands.

    Pass one actor mask, not the whole multi-actor label map. Only components
    entering from the requested side count. These defaults describe take 11.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.dtype != np.bool_ or min(mask.shape) < 16:
        raise ValueError("expected one 2-D boolean mask, at least 16x16")
    if side not in ("left", "right"):
        raise ValueError("choose left or right")
    if not 0 <= head[0] < head[1] <= shoulder[0] < shoulder[1] <= 1:
        raise ValueError("expected ordered, non-overlapping head and shoulder bands")
    h, w = mask.shape
    if side == "right":
        mask = mask[:, ::-1]
    clean = cv.morphologyEx(mask.astype(np.uint8), cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv.connectedComponentsWithStats(clean)
    at_edge = np.zeros(n, dtype=bool)
    at_edge[1:] = stats[1:, cv.CC_STAT_LEFT] < max(2, round(w * 0.006))
    xs = np.where(at_edge[labels], np.arange(1, w + 1), 0).max(axis=1)

    def measure(band):
        rows = xs[round(h * band[0]) : round(h * band[1])]
        if not len(rows):
            raise ValueError("height band does not contain any rows")
        return float(np.percentile(rows, 65) / w)

    top, lower = measure(head), measure(shoulder)
    return {"head": top, "shoulder": lower, "ratio": lower / top if top else None}


def review_edge(profiles, *, ratio=1 / 3, min_head=0.07, persistence=3, offset=0):
    """Return half-open runs for human review. Frame units, calibrated on one side entry."""
    if not 0 < ratio <= 1 or not 0 < min_head <= 1:
        raise ValueError("thresholds must be in (0,1]")
    if type(persistence) is not int or persistence < 1 or type(offset) is not int or offset < 0:
        raise ValueError("invalid persistence or offset")
    narrow = [p["head"] >= min_head and p["shoulder"] < ratio * p["head"] for p in profiles]
    return [
        [start + offset, end + offset]
        for start, end in intervals(narrow)
        if end - start >= persistence
    ]


def edge_summary(profiles, *, offset=0, min_head=0.07, ratio=1 / 3):
    """Separate missing evidence from narrow shoulders, including isolated events."""
    sustained = review_edge(profiles, min_head=min_head, ratio=ratio, offset=offset)
    narrow = review_edge(profiles, min_head=min_head, ratio=ratio, persistence=1, offset=offset)
    unseen = [row["head"] < min_head for row in profiles]
    return {
        "review": sustained,
        "narrow_all": narrow,
        "head_unmeasurable": [[a + offset, b + offset] for a, b in intervals(unseen)],
        "measurable_frames": int(len(unseen) - sum(unseen)),
    }


def scan(path, *, start, end, mode, side):
    """Demo adapters only. Input ID is pure red, output coat is powder blue."""
    if start < 0 or end <= start or mode not in ("red-id", "blue-coat"):
        raise ValueError("invalid frame range or source type")
    video = cv.VideoCapture(str(path))
    rows = []
    try:
        for i in range(end):
            if not video.grab():
                raise ValueError(f"missing frame {i}")
            if i < start:
                continue
            ok, im = video.retrieve()
            if not ok:
                raise ValueError(f"cannot decode frame {i}")
            if mode == "red-id":
                mask = cv.inRange(im, (0, 0, 160), (95, 95, 255)) > 0
            else:
                b, g, r = cv.split(im.astype(np.int16))
                mask = (b - r > 24) & (b - g > 4) & (g - r > 5) & (b > 65)
            rows.append(edge_profile(mask, side=side))
    finally:
        video.release()
    return dict(start=start, end=end, **edge_summary(rows, offset=start), profile=rows)


def main():
    parser = argparse.ArgumentParser(description="侧边入场轮廓复核，帧号从 0 起，终点不含")
    parser.add_argument("path", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--mode", required=True, choices=["red-id", "blue-coat"])
    parser.add_argument("--side", choices=["left", "right"], default="left")
    print(json.dumps(scan(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
