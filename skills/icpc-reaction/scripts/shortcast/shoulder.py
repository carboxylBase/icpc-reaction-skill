"""Prepare a paired shoulder cue for one close-up side entrance. No inference."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from .edge_review import edge_profile
from .entry_support import propose_support
from .graph import build_graph
from .media import SLOTS, digest, dump, tracking_preview, write_ids
from .pipeline import inspect_job, report
from .planning import intervals


def _head_component(person):
    """Use a single denoised component in the upper edge band as the seed."""
    h, w = person.shape
    clean = cv.morphologyEx(person.astype(np.uint8), cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv.connectedComponentsWithStats(clean)
    areas = np.bincount(labels[: round(0.19 * h)].ravel(), minlength=n)
    areas[0] = 0
    areas[stats[:, cv.CC_STAT_LEFT] >= max(2, round(w * 0.006))] = 0
    if not areas.any():
        return np.zeros_like(person, dtype=bool)
    head = labels == areas.argmax()
    if edge_profile(head)["head"] < 0.07:
        return np.zeros_like(person, dtype=bool)
    return head


def _sampling_rows(person):
    """Only sample the inside of the later actor, connected to the frame edge."""
    h, w = person.shape
    radius = max(1, round(0.008 * h))
    core = cv.erode(person, np.ones((2 * radius + 1,) * 2, np.uint8))
    widths = np.logical_and.accumulate(core, axis=1).sum(axis=1)
    y = np.arange(h)
    rows = np.flatnonzero((y >= 0.39 * h) & (y < 0.69 * h) & (widths >= 0.045 * w))
    return widths, rows


def _addition(frame, person, target, age, until_donor):
    """A bounded shoulder taper, clipped behind all other labelled actors."""
    h, w = person.shape
    profile = edge_profile(person)
    y = np.arange(h) / h
    outline = np.interp(
        y,
        [0.19, 0.225, 0.255, 0.31, 0.40, 0.53, 0.66, 0.78, 0.88, 0.91],
        [0, 0.08, 0.32, 0.70, 0.91, 1, 1.06, 1.02, 0.90, 0],
    )
    current = profile["shoulder"] * w
    ramp = np.clip((profile["head"] - 0.035) / 0.078, 0, 1)
    desired = min(0.135 * w, profile["head"] * w * target * ramp)
    if current >= desired:
        return np.zeros_like(person), np.zeros(h, dtype=int)
    blank = (frame == 255).all(axis=2)
    allowed = np.logical_and.accumulate(person | blank, axis=1)
    width = current + min(1, until_donor / 4) * (desired - current)
    x = np.arange(w)
    candidate = allowed & (x < (outline * width)[:, None])
    _, components = cv.connectedComponents((person | candidate).astype(np.uint8))
    seed = _head_component(person)
    head = np.unique(components[seed])
    active = blank & candidate & np.isin(components, head)
    # Avoid showing a separate torso before the head reaches the frame.
    reach = np.where(active, x + 1, 0).max(axis=1)
    depth = np.arange(h) / h <= 0.44 + 0.19 * age
    active &= depth[:, None] & (x < (reach * min(1, (age + 1) / 2))[:, None])
    _, components = cv.connectedComponents((person | active).astype(np.uint8))
    head = np.unique(components[seed])
    return active & np.isin(components, head), reach


def propose_drive(drive, labels, *, slot, side="left", gain=1.4):
    """Return independent BGR and identity inputs plus evidence, or unchanged copies and None.

    Tuned for a static 15 fps close-up, one late entrant at the top corner.
    The new area occludes background. The cue is a suggested silhouette, not
    an observation of a limb outside the camera. Never use on a final render.
    """
    if (
        not isinstance(drive, np.ndarray)
        or not isinstance(labels, np.ndarray)
        or drive.dtype != np.uint8
        or labels.dtype != np.uint8
        or labels.ndim != 4
        or labels.shape[-1] != 3
        or not 1 <= len(labels) <= 81
        or min(labels.shape[1:3]) < 16
        or drive.shape != (len(labels), 2 * labels.shape[1], 2 * labels.shape[2], 3)
        or not isinstance(slot, str)
        or slot not in SLOTS
        or side not in ("left", "right")
    ):
        raise ValueError("Expected matching 2:1 BGR8 and ID clips, a slot and an edge")
    if type(gain) not in (float, int) or gain not in (1.0, 1.4):
        raise ValueError("Choose a tested shoulder gain of 1.0 or 1.4")
    if side == "right":
        rgb, masks, info = propose_drive(
            drive[:, :, ::-1], labels[:, :, ::-1], slot=slot, gain=gain
        )
        return rgb[:, :, ::-1].copy(), masks[:, :, ::-1].copy(), info
    color = SLOTS[slot]
    result, new = drive.copy(), labels.copy()
    for frame in labels:
        if not np.all((frame == 0) | (frame == 255)):
            raise ValueError("ID frames must use white and RGB primaries")
        if not np.isin((frame == 255).sum(2), (1, 3)).all():
            raise ValueError("ID frames must use white and RGB primaries")
    presence = intervals([bool(cv.countNonZero(cv.inRange(f, color, color))) for f in labels])
    if len(presence) != 1 or presence[0][0] == 0:
        return result, new, None
    _, cues = propose_support(labels, slot=slot)
    if not cues:
        return result, new, None
    ev = cues[0]
    start = ev["span"][0]
    donor = ev["anchors"][1]
    h, w = drive.shape[1:3]
    anchors = [_head_component(cv.inRange(labels[i], color, color)) for i in ev["anchors"]]
    # A second blob of the same ID below an occluder cannot establish a shoulder.
    ratios = [edge_profile(mask)["ratio"] or 0 for mask in anchors]
    if min(ratios) < 0.5:
        return result, new, None
    ev["ratio"] = float(np.clip(np.median(ratios), 0.5, 0.8))
    actor = anchors[1].astype(np.uint8)
    widths, rows = _sampling_rows(cv.resize(actor, (w, h), interpolation=cv.INTER_NEAREST))
    if len(rows) < 0.125 * h:
        return result, new, None
    counts = {}
    for i in range(start + 1, donor):
        person = cv.inRange(labels[i], color, color) > 0
        area, reach = _addition(labels[i], person, gain * ev["ratio"], i - start - 1, donor - i)
        if not area.any():
            continue
        new[i][area] = color
        added = cv.resize(area.astype(np.uint8), (w, h), interpolation=cv.INTER_NEAREST)
        y, x = np.where(added)
        # Keep the donor sampling grid stable while the cue gradually appears.
        extent = 2 * np.repeat(reach, 2)
        v = np.interp(y / h, [0.20, 0.40, 0.65, 0.9], [0, 0.19, 0.71, 1])
        sy = rows[np.rint(v * (len(rows) - 1)).astype(int)]
        sx = np.rint((x + 0.5) / extent[y] * widths[sy]).astype(int)
        sx = np.minimum(sx, widths[sy] - 1)
        result[i, y, x] = drive[donor, sy, sx]
        counts[str(i)] = len(y)
    if not counts:
        return result, new, None
    return result, new, dict(ev, donor=donor, gain=gain, counts=counts)


def _decode(path, count):
    reader = cv.VideoCapture(str(path))
    try:
        frames = []
        for _ in range(count):
            ok, frame = reader.read()
            if not ok:
                raise ValueError(f"Unable to read {path.name}")
            frames.append(frame)
        return np.stack(frames)
    finally:
        reader.release()


def prepare_shoulder(job: Path, output: Path, *, actor: str, side="left", gain=1.4):
    """Write an independent renderable job only when one entrance is supported."""
    job = job.resolve()
    if output.is_symlink() or output.exists():
        raise FileExistsError(f"Choose a new job directory: {output}")
    output = output.resolve()
    if job in output.parents:
        raise ValueError("Keep the variant outside the original job")
    m = inspect_job(job)
    build_graph(m, "shortcast_preview", "shortcast_preview")
    count, padded = m["frames"], m["padded"]
    if (
        "shoulder_trial" in m
        or not 1 <= count <= padded <= 81
        or m["fps"] != 15
        or m["width"] * m["height"] > 1280 * 720
    ):
        raise ValueError("Use an original short shot at 15 fps up to 81 frames and 720p area")
    matching = [a["slot"] for a in m["actors"] if a["id"] == actor]
    if len(matching) != 1 or sum(a["slot"] == matching[0] for a in m["actors"]) != 1:
        raise ValueError("Choose one actor with a unique ID slot")
    slot = matching[0]
    # Exclude repeated end padding from any decision about future evidence.
    rgb, ids, info = propose_drive(
        _decode(job / "files/drive.mp4", count),
        _decode(job / "files/ids.mkv", count),
        slot=slot,
        side=side,
        gain=gain,
    )
    if info is None:
        raise ValueError("No supported edge entrance with a later connected shoulder")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "variant"
        files = stage / "files"
        files.mkdir(parents=True)
        for name in m["assets"]:
            shutil.copyfile(job / "files" / name, files / name)
        # FFV1 in BGR preserves the actual conditioning pixels, including primary IDs.
        for name, clip in (("shoulder.mkv", rgb), ("shoulder_id.mkv", ids)):
            write_ids(files / name, clip, padded)
            m["assets"][name] = digest(files / name)
        m["shoulder_trial"] = dict(mode="grow", actor=actor, slot=slot, side=side, **info)
        m.setdefault("warnings", []).append(
            f"{actor} 侧面入场试验，取片内 F{info['donor']} 的衣袖区域引导肩部。"
            "新增区域会遮住部分原背景。请检查入场时刻、手臂和前景。质检仍以原轨迹为准。"
        )
        tracking_preview(files / "shoulder.mkv", ids, stage / "tracks.mp4")
        dump(stage / "manifest.json", m)
        dump(
            stage / "prompt.json",
            {"prompt": build_graph(m, "shortcast_preview", "shortcast_preview")},
        )
        inspect_job(stage)
        report(stage, m)
        stage.rename(output)
    return m


def main(args=None):
    parser = argparse.ArgumentParser(prog="python -m shortcast.shoulder", description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--actor", required=True, help="actor ID in the job, not the tracking color"
    )
    parser.add_argument("--side", choices=("left", "right"), default="left")
    parser.add_argument(
        "--gain",
        type=float,
        choices=(1.0, 1.4),
        default=1.4,
        help="target shoulder ratio relative to later frames (default 1.4)",
    )
    opt = parser.parse_args(args)
    try:
        m = prepare_shoulder(opt.job, opt.output, actor=opt.actor, side=opt.side, gain=opt.gain)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, cv.error) as exc:
        parser.error(str(exc))
    print("取样帧", m["shoulder_trial"]["donor"], "改动帧数", len(m["shoulder_trial"]["counts"]))
    print("已离线准备，尚未提交推理", opt.output / "review.html")


if __name__ == "__main__":
    main()
