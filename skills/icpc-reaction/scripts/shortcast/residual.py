"""Optional local screening for face-like remnants on tracked actors.

Haar cascades test appearance only. Small, occluded and side-on faces may be
missed, and a human-like character can itself trigger a review flag.
"""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path

import cv2 as cv

from .quality import _match, _slot_region, _target


def _cascade(name):
    path = Path(cv.data.haarcascades) / f"haarcascade_{name}.xml"
    if not path.is_file():
        raise RuntimeError(f"OpenCV 缺少本地检测文件 {path.name}")
    model = cv.CascadeClassifier(str(path))
    if model.empty():
        raise RuntimeError(f"无法加载 OpenCV 检测文件 {path.name}")
    return model


def _candidates(image, masks, actors, face, eye):
    height, width = image.shape[:2]
    # A clipped face can have only one eye in the frame. Reflect just the
    # sides for the proposal stage. Only original pixels count for overlap.
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    pad = round(height * 0.28)
    padded = cv.copyMakeBorder(gray, 0, 0, pad, pad, cv.BORDER_REFLECT_101)
    minimum = max(24, round(height * 0.1))
    boxes, votes = face.detectMultiScale2(
        padded, scaleFactor=1.07, minNeighbors=3, minSize=(minimum, minimum)
    )
    hits = {}
    for box, neighbors in zip(boxes, votes):
        x, y, w, h = map(int, box)
        left, right = max(x - pad, 0), min(x + w - pad, width)
        if right - left < 0.4 * w:
            continue
        # Prefer the eye band when one person's jaw is hidden behind another.
        roi = masks[y : y + h // 2, left:right]
        overlap, name, target = max(
            (cv.countNonZero(_slot_region(roi, slot)), name, color) for name, slot, color in actors
        )
        if overlap < 0.5 * roi.shape[0] * roi.shape[1]:
            continue
        candidate = cv.resize(padded[y : y + h, x : x + w], (96, 96))
        _, counts = eye.detectMultiScale2(
            candidate[:66],
            scaleFactor=1.12,
            minNeighbors=3,
            minSize=(16, 16),
            maxSize=(42, 42),
        )
        if not len(counts):
            continue
        # Large cartoon eyes also trigger Haar. Where the face already has
        # the requested color, require stronger evidence for both features.
        if target is not None:
            crop = cv.cvtColor(image[y : y + h, left:right], cv.COLOR_BGR2HSV)
            matched = _match(crop, target)
            if cv.countNonZero(matched) >= 0.45 * matched.size:
                if neighbors < 6 or max(counts) < 20:
                    continue
        if name not in hits or neighbors > hits[name][0]:
            rect = [left / width, y / height, (right - left) / width, h / height]
            hits[name] = int(neighbors), [round(v, 5) for v in rect]
    return {name: rect for name, (_, rect) in hits.items()}


def residual_flags(masks: Path, rendered: Path, manifest: dict) -> list[dict]:
    """Inspect every real frame. Each half-open range includes its first box.

    box_xywh is normalized to the rendered frame, excluding mirrored pixels.
    A flag requests visual review and does not establish anyone's identity.
    """
    actors = [
        (a["id"], a["slot"], _target(a["color"]) if a.get("color") else None)
        for a in manifest["actors"]
    ]
    if not actors:
        return []
    face = _cascade("frontalface_default")
    eye = _cascade("eye")
    flags, previous = [], {}
    with ExitStack() as stack:
        ids = cv.VideoCapture(str(masks))
        stack.callback(ids.release)
        result = cv.VideoCapture(str(rendered))
        stack.callback(result.release)
        if not ids.isOpened() or not result.isOpened():
            raise ValueError("无法读取编号视频或生成片段")
        for i in range(int(manifest["frames"])):
            ok, mask = ids.read()
            valid, frame = result.read()
            if not ok or not valid:
                raise ValueError(f"第 {i} 帧读取失败，检查编号视频和生成片段长度")
            height, width = frame.shape[:2]
            scale = min(1.0, 512 / max(height, width))
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            image = cv.resize(frame, size, interpolation=cv.INTER_AREA)
            labels = cv.resize(mask, size, interpolation=cv.INTER_NEAREST)
            for actor, box in _candidates(image, labels, actors, face, eye).items():
                if actor in previous and previous[actor]["end"] == i:
                    previous[actor]["end"] = i + 1
                else:
                    entry = dict(actor=actor, reason="face_like", start=i, end=i + 1, box_xywh=box)
                    previous[actor] = entry
                    flags.append(entry)
    return flags
