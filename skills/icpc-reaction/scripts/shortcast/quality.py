"""CPU review of color and placement, not a face or identity detector.

The ID video defines *when* and *where* each actor belongs. A newly painted
region with the requested hue is only a proxy for that actor. Bad tracks,
near-identical colors, occlusion and large lighting changes need human review.
"""

import re
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

_CHANNEL = {"blue": 0, "green": 1, "red": 2}  # OpenCV reads BGR
_KERNEL = np.ones((3, 3), np.uint8)


def _slot_region(ids, slot):
    lo = [0, 0, 0]
    hi = [95, 95, 95]
    lo[_CHANNEL[slot]] = 160
    hi[_CHANNEL[slot]] = 255
    return cv2.inRange(ids, tuple(lo), tuple(hi))


def _target(color):
    if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        raise ValueError(f"Expected #RRGGBB, got {color!r}")
    rgb = np.array([[list(bytes.fromhex(color[1:]))]], dtype=np.uint8)
    return tuple(map(int, cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[0, 0]))


def _match(hsv, target):
    hue, sat, value = target
    if sat < 35 or value < 45:
        # Hue becomes unstable for neutral and very dark colors.
        return cv2.inRange(
            hsv,
            (0, 0, max(0, value - 32)),
            (179, 255 if value < 45 else 55, min(255, value + 32)),
        )

    # One hue step is two degrees in OpenCV's 8-bit HSV.
    # Allow shading but avoid treating pale walls as saturated costumes.
    lo, hi = (hue - 11) % 180, (hue + 11) % 180
    lower = (lo, max(30, sat // 2), max(40, value * 2 // 5))
    upper = (hi, min(255, sat * 2 + 20), 255)
    if lo <= hi:
        return cv2.inRange(hsv, lower, upper)
    return cv2.bitwise_or(
        cv2.inRange(hsv, lower, (179, *upper[1:])),
        cv2.inRange(hsv, (0, *lower[1:]), upper),
    )


def _check(expected, original, output, changed, target):
    area = expected.size
    tracked = cv2.countNonZero(expected)
    visible = tracked >= max(9, area * 0.002)
    painted = cv2.bitwise_and(_match(output, target), changed)
    painted = cv2.morphologyEx(painted, cv2.MORPH_OPEN, _KERNEL)
    overlap = cv2.countNonZero(cv2.bitwise_and(expected, painted))
    if visible and overlap >= 0.12 * tracked:
        return visible, None

    # Suppress original balloons, clothes and signs, including small shifts
    # near their boundaries. Scattered matching pixels are not a character.
    existing = cv2.dilate(_match(original, target), _KERNEL)
    novel = cv2.bitwise_and(painted, cv2.bitwise_not(existing))
    _, _, stats, _ = cv2.connectedComponentsWithStats(novel)
    largest = int(stats[1:, cv2.CC_STAT_AREA].max(initial=0))
    elsewhere = largest >= max(12, area * 0.006)
    if not visible and not elsewhere:
        return visible, None
    reason = "misplaced" if elsewhere else "missing"
    if not visible:
        reason = "unexpected"
    return visible, {
        "reason": reason,
        "mask_fraction": round(tracked / area, 5),
        "covered": round(overlap / tracked, 5) if visible else None,
        "new_blob_fraction": round(largest / area, 5),
    }


def _read(video, path, index, size, interpolation):
    ok, frame = video.read()
    if not ok:
        raise ValueError(f"Cannot decode frame {index} of {path}")
    return cv2.resize(frame, size, interpolation=interpolation)


def review_clip(source: Path, masks: Path, rendered: Path, manifest: dict) -> dict:
    """Compare aligned clips at equal FPS. End indices are exclusive.

    Inspect every unpadded frame, including a single bad last frame. Each
    flag's measurements are for its first frame. Fractions are of the whole
    frame except 'covered', which is relative to the actor's visible mask.
    """
    frames = int(manifest["frames"])
    if frames <= 0:
        raise ValueError("frames must be positive")
    warnings = []
    actors = []
    for actor in manifest["actors"]:
        name = actor["id"]
        if not actor.get("color"):
            warnings.append(f"{name}: no color supplied, skipped color review")
            continue
        actors.append((name, actor["slot"], _target(actor["color"])))

    first = {name: None for name, _, _ in actors}
    flags = []
    report = {"frames": frames, "flags": flags, "warnings": warnings, "first_visible": first}
    if not actors:
        return report

    active = {}
    with ExitStack() as stack:
        videos = []
        for path in (source, masks, rendered):
            video = cv2.VideoCapture(str(path))
            stack.callback(video.release)
            if not video.isOpened():
                raise ValueError(f"Cannot open video {path}")
            videos.append(video)
        drive, ids, result = videos
        width = int(ids.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(ids.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if min(width, height) < 1:
            raise ValueError(f"Invalid ID video dimensions for {masks}")
        scale = min(1.0, 320 / max(width, height))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        for i in range(frames):
            src = _read(drive, source, i, size, cv2.INTER_AREA)
            labels = _read(ids, masks, i, size, cv2.INTER_NEAREST)
            dst = _read(result, rendered, i, size, cv2.INTER_AREA)
            unchanged = cv2.inRange(cv2.absdiff(src, dst), (0, 0, 0), (27, 27, 27))
            changed = cv2.bitwise_not(unchanged)
            original = cv2.cvtColor(src, cv2.COLOR_BGR2HSV)
            output = cv2.cvtColor(dst, cv2.COLOR_BGR2HSV)
            for name, slot, target in actors:
                visible, issue = _check(
                    _slot_region(labels, slot), original, output, changed, target
                )
                if visible and first[name] is None:
                    first[name] = i
                if issue is None:
                    active.pop(name, None)
                elif name in active and active[name]["reason"] == issue["reason"]:
                    active[name]["end"] = i + 1
                else:
                    flag = {"start": i, "end": i + 1, "actor": name, **issue}
                    flags.append(flag)
                    active[name] = flag

    for flag in flags:
        entry = first[flag["actor"]]
        if flag["reason"] == "unexpected" and entry is not None and flag["end"] <= entry:
            flag["reason"] = "early_entry"
    for name, entry in first.items():
        if entry is None:
            warnings.append(f"{name}: no visible ID region, could not check replacement")
    return report
