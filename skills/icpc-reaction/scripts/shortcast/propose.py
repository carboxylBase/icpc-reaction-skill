"""Read-only visibility and seam proposals for an existing prepared job."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np

from .media import SLOTS, digest, load
from .planning import analyse, intervals, validate_actors
from .seams import motion_windows
from .visibility import plan_visibility


def _sample(frame, labels, size, actors):
    image = cv.resize(frame, size, interpolation=cv.INTER_AREA)
    ids = cv.resize(labels, size, interpolation=cv.INTER_NEAREST)
    b, g, r = cv.split(ids)
    occupied = cv.inRange(cv.max(cv.max(b, g), r), 160, 255) & cv.inRange(
        cv.min(cv.min(b, g), r), 0, 95
    )
    masks = []
    for actor in actors:
        channel = SLOTS[actor["slot"]].index(255)
        lo, hi = [0] * 3, [95] * 3
        lo[channel], hi[channel] = 160, 255
        masks.append(cv.inRange(ids, tuple(lo), tuple(hi)))
    return image, occupied, masks


def _motion(previous, current):
    # Match the source side of long-04: union of both actor masks, excluding
    # other actors in either frame. For multiple people protect the fastest.
    a, occupied_a, masks_a = previous
    b, occupied_b, masks_b = current
    delta = cv.absdiff(a, b)
    scores = []
    for left, right in zip(masks_a, masks_b):
        if min(cv.countNonZero(left), cv.countNonZero(right)) < max(9, left.size * 0.002):
            continue
        region = (left | right) & ~((occupied_a & ~left) | (occupied_b & ~right))
        if cv.countNonZero(region) >= left.size * 0.002:
            scores.append(sum(cv.mean(delta, mask=region)[:3]) / 3)
    return max(scores, default=None)


def _measure(job, manifest, actors):
    n, w, h = (manifest[k] for k in ("frames", "width", "height"))
    if any(type(side) is not int or not 64 <= side <= 2048 for side in (w, h)):
        raise ValueError("Expected prepared job dimensions within 64–2048 pixels")
    motion_size = (384, round(384 * h / w))
    with ExitStack() as stack:
        caps = []
        for name in ("drive.mp4", "ids.mkv"):
            path = job / "files" / name
            expected = manifest.get("assets", {}).get(name)
            if expected and digest(path) != expected:
                raise ValueError(f"SHA-256 mismatch for {name}")
            cap = cv.VideoCapture(str(path))
            stack.callback(cap.release)
            size = (int(cap.get(cv.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv.CAP_PROP_FRAME_HEIGHT)))
            allowed = [(w, h), (w // 2, h // 2)] if name == "ids.mkv" else [(w, h)]
            if size not in allowed or abs(cap.get(cv.CAP_PROP_FPS) - 15) > 0.01:
                raise ValueError(f"Unexpected dimensions or frame rate for {name}")
            caps.append(cap)
        # analyse needs the entire shot for the head band and temporal IoU.
        # Bound its input to 8M pixels and retain only two RGB motion samples.
        mask_w, mask_h = size
        scale = min(1.0, (8_000_000 / (n * mask_w * mask_h)) ** 0.5)
        analysis_size = int(mask_w * scale), int(mask_h * scale)
        gray = np.empty((n, *analysis_size[::-1]), np.uint8)
        labels = np.empty((*gray.shape, 3), np.uint8)
        previous, motion = None, []
        for i in range(n):
            ok, frame = caps[0].read()
            good, ids = caps[1].read()
            if not ok or not good:
                raise ValueError(f"Decoded only {i}/{n} real frames")
            cv.resize(
                cv.cvtColor(frame, cv.COLOR_BGR2GRAY),
                analysis_size,
                gray[i],
                interpolation=cv.INTER_AREA,
            )
            cv.resize(ids, analysis_size, labels[i], interpolation=cv.INTER_NEAREST_EXACT)
            if n > 150:
                current = _sample(frame, ids, motion_size, actors)
                if previous is not None:
                    motion.append(_motion(previous, current))
                previous = current
    tracks = {a["id"]: analyse(labels, a, gray) for a in actors}
    visibility = plan_visibility(tracks)
    visibility["analysis_size"] = list(analysis_size)
    return visibility, motion, motion_size


def _summary(plan, motion):
    cuts = [s + overlap for s, _, overlap in plan[1:]]
    scores = [motion[c - 1] for c in cuts]
    valid = bool(scores) and None not in scores
    return dict(
        windows=[dict(start=s, length=length, overlap=h) for s, length, h in plan],
        decoded_frames=sum(length for _, length, _ in plan),
        cuts=cuts,
        drive=scores,
        mean=sum(scores) / len(scores) if valid else None,
        max=max(scores) if valid else None,
    )


def _blocked_frames(n, visibility, motion, protected):
    # Never treat lost tracking as a low-motion opportunity. Missing pair i
    # makes frames i and i+1 uncertain. Also protect visibility transitions.
    blocked = np.zeros(n, dtype=bool)
    for a, b in protected:
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= n:
            raise ValueError("Expected protected spans within real frames")
        blocked[a:b] = True
    for event in visibility["events"]:
        if event["type"] != "present":
            blocked[event["frame"]] = True
    for spans in visibility["appearances"].values():
        for span in spans:
            for a, b in span["gaps"]:
                blocked[a:b] = True
    for i, value in enumerate(motion):
        if value is None:
            blocked[i : i + 2] = True
    return blocked


def propose(job: Path, *, protected=(), extra_window=False):
    m = load(job / "manifest.json")
    n = m["frames"]
    protected = tuple(protected)
    if type(n) is not int or not 5 <= n <= 901 or m["fps"] != 15 or m["padded"] != n + (1 - n) % 4:
        raise ValueError("Expected 5–901 real frames at 15 fps and 0–3 padding frames")
    if n <= 150 and (protected or extra_window):
        raise ValueError("Seam options require a long take of at least 151 frames")
    if any(not 0 <= a < b <= n for a, b in protected):
        raise ValueError("Expected protected spans within real frames")
    visibility, motion, size = _measure(job, m, validate_actors(m))
    report = dict(visibility=visibility)
    if n <= 150:
        return report

    baseline = [(v["start"], v["length"], v["overlap"]) for v in m["windows"]]
    end = 0
    for s, length, overlap in baseline:
        if s + overlap != end or end >= n or length <= overlap:
            raise ValueError("Invalid window coverage in manifest")
        end = s + length
    if end != m["padded"]:
        raise ValueError("Windows must cover exactly the padded length")
    protected = intervals(_blocked_frames(n, visibility, motion, protected))
    scores = [v if v is not None else 255.0 for v in motion]
    plan = motion_windows(n, scores, protected=protected, extra_window=extra_window)
    report["seams"] = dict(
        motion_size=list(size),
        protected=protected,
        baseline=_summary(baseline, motion),
        proposed=_summary(plan, motion),
    )
    return report


def _span(value):
    try:
        a, b = map(int, value.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected START:END") from exc
    return a, b


def main(args=None):
    parser = argparse.ArgumentParser(prog="python -m shortcast.propose", description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument(
        "--protect",
        metavar="START:END",
        type=_span,
        action="extend",
        nargs="+",
        default=[],
        help="Zero-based half-open frame intervals",
    )
    parser.add_argument("--extra-window", action="store_true", help="Budget one additional window")
    options = parser.parse_args(args)
    try:
        report = propose(options.job, protected=options.protect, extra_window=options.extra_window)
    except (OSError, ValueError, TypeError, KeyError, cv.error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
