"""Optional read-only check for localized source texture inside tracked subjects."""

from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np

from .media import check_clip, digest, load, probe
from .planning import intervals
from .quality import _read, _slot_region, review_clip


def _mean(x):
    # Stride 6, 12x12 cells. Ignore samples touching the padded border.
    return cv.boxFilter(x, cv.CV_32F, (12, 12))[6:-5:6, 6:-5:6]


def _features(raw, out):
    a, b = (cv.cvtColor(z, cv.COLOR_BGR2GRAY).astype(np.float32) for z in (raw, out))
    ma, mb = _mean(a), _mean(b)
    var_a = np.maximum(0, _mean(a * a) - ma * ma)
    var_b = np.maximum(0, _mean(b * b) - mb * mb)
    corr = (_mean(a * b) - ma * mb) / np.maximum(np.sqrt(var_a * var_b), 1)
    match = (corr >= 0.72) & (_mean(abs(a - b)) <= 22)
    match &= np.abs(_mean(raw) - _mean(out)).max(axis=2) < 25
    return var_a >= 36, match


def _cluster(cells):
    if min(cells.shape) < 2:
        return False
    return bool((cells[:-1, :-1] & cells[1:, :-1] & cells[:-1, 1:] & cells[1:, 1:]).any())


def texture(mask, features):
    """Return None for insufficient evidence, not a clean result."""
    textured, match = features
    valid = (_mean(mask) > 254.9) & textured
    if not _cluster(valid):
        return None
    return _cluster(valid & match)


def scan(job: Path, manifest: dict, *, video: Path | None = None):
    """Scan every real frame. Ranges use zero-based half-open job indices."""
    n = manifest["frames"]
    width, height = manifest["width"], manifest["height"]
    if n < 1 or min(width, height) < 48:
        raise ValueError("任务时长或画布尺寸不足")
    scale = min(0.5, 512 / width)
    size = (round(width * scale), round(height * scale))
    actors = manifest["actors"]
    data = {
        a["id"]: {"source_texture": [], "insufficient_texture": [], "visible": []} for a in actors
    }
    paths = [job / "files" / "drive.mp4", video or job / "result.mp4", job / "files" / "ids.mkv"]
    with ExitStack() as stack:
        caps = []
        for path in paths:
            cap = cv.VideoCapture(str(path))
            stack.callback(cap.release)
            if not cap.isOpened():
                raise ValueError(f"无法读取 {path}")
            caps.append(cap)
        for i in range(n):
            raw, out, ids = [
                _read(c, p, i, size, cv.INTER_NEAREST if j == 2 else cv.INTER_AREA)
                for j, (c, p) in enumerate(zip(caps, paths))
            ]
            features = _features(raw, out)
            for a in actors:
                mask = _slot_region(ids, a["slot"])
                visible = bool(cv.countNonZero(mask))
                hit = texture(mask, features) if visible else False
                actor = data[a["id"]]
                actor["visible"].append(visible)
                actor["source_texture"].append(hit is True)
                actor["insufficient_texture"].append(hit is None)
    return {name: {k: intervals(v) for k, v in fields.items()} for name, fields in data.items()}


def audit(job: Path):
    m = load(job / "manifest.json")
    if m.get("version") != 1:
        raise ValueError("不支持的任务版本")
    for name, factor in (("drive.mp4", 1), ("ids.mkv", 2)):
        path = job / "files" / name
        if digest(path) != m["assets"][name]:
            raise ValueError(f"输入文件校验失败 {name}")
        check_clip(path, m["padded"], m["width"] // factor, m["height"] // factor)
    path = job / "result.mp4"
    check_clip(path, m["frames"], m["width"], m["height"])
    return {"frames": m["frames"], "sha256": digest(path), "actors": scan(job, m)}


def _join(start, cut, tracks, flags):
    """Intersect with history only. Never consult frames at or after the cut."""

    def clip(spans):
        return [[max(a, start), min(b, cut)] for a, b in spans if b > start and a < cut]

    actors = {}
    for name, fields in tracks.items():
        row = {key: clip(ranges) for key, ranges in fields.items()}
        # The "early_entry" refinement depends on visibility later in the shot.
        row["placement"] = [
            {"span": span, "reason": "unexpected" if f["reason"] == "early_entry" else f["reason"]}
            for f in flags
            if f["actor"] == name
            for span in clip([(f["start"], f["end"])])
        ]
        # A one-frame warning is worth seeing. Do not treat missing evidence as clean.
        review = bool(row["source_texture"] or row["placement"])
        if not review and (not row["visible"] or row["insufficient_texture"]):
            review = None
        actors[name] = {**row, "review": review}
    return {"history": [start, cut], "cut": cut, "actors": actors}


def audit_joins(job: Path, prefix: Path | None = None):
    """Check carry frames from a full shot or a rendered prefix ending at a cut."""
    from .graph import build_graph
    from .pipeline import inspect_job

    m = inspect_job(job)
    build_graph(m, "shortcast_preview", "shortcast_preview")
    joins = [(w["start"], w["start"] + w["overlap"]) for w in m["windows"] if w["overlap"]]
    if not joins or not m.get("carry_history", True):
        raise ValueError("No carried history to check")
    video = prefix or job / "result.mp4"
    n = m["frames"]
    if prefix is not None:
        n = probe(video)[3]
        if n not in {cut for _, cut in joins}:
            raise ValueError("Expected a prefix from F0 ending just before a carried cut")
    # The model reads the previous decoder's tail. A very short middle window
    # can pass on frames trimmed from the export, which we cannot inspect here.
    windows = m["windows"]
    for left, right in zip(windows, windows[1:]):
        if (
            right["start"] + right["overlap"] <= n
            and right["start"] < left["start"] + left["overlap"]
        ):
            raise ValueError("History includes discarded decoder frames absent from this export")
    check_clip(video, n, m["width"], m["height"])
    limited = dict(m, frames=n)
    tracks = scan(job, limited, video=video)
    color = review_clip(job / "files/drive.mp4", job / "files/ids.mkv", video, limited)
    return {
        "frames": n,
        "sha256": digest(video),
        "warnings": color["warnings"],
        "joins": [_join(start, cut, tracks, color["flags"]) for start, cut in joins if cut <= n],
    }
