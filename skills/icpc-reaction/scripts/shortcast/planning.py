"""Shot-level temporal analysis and paired reference conditioning. All frames are zero based."""

from __future__ import annotations

import math
import re

import cv2 as cv
import numpy as np

from .media import SLOTS


def windows(n, *, long_video=False):
    if type(long_video) is not bool:
        raise ValueError("long_video 必须是布尔值")
    if long_video and n > 150:
        if n > 901:
            raise ValueError("长镜头试验模式最多支持 901 帧")
        # Each additional full window adds 76 frames. Split a short final
        # stretch evenly instead of allocating an almost empty extra window.
        padded = 4 * math.ceil((n - 1) / 4) + 1
        chunks = []
        start = 0
        while padded - start > 157:
            chunks.append((start, 81, 5 if start else 0))
            start += 76
        remaining = padded - start
        first = 81 if remaining >= 141 else 4 * math.ceil((remaining + 3) / 8) + 1
        chunks.append((start, first, 5 if start else 0))
        chunks.append((start + first - 5, remaining - first + 5, 5))
        return chunks
    if not 5 <= n <= 150:
        raise ValueError("第一阶段每段须为 5–150 帧（15 fps），请先分镜")
    if n <= 81:
        return [(0, 4 * math.ceil((n - 1) / 4) + 1, 0)]
    # Balance the windows so an 82-frame shot never becomes 81 + 6.
    first = 4 * math.ceil((n + 3) / 8) + 1
    return [(0, first, 0), (first - 5, 4 * math.ceil((n - first + 4) / 4) + 1, 5)]


def intervals(bits):
    edges = np.flatnonzero(np.diff(np.r_[False, bits, False].astype(np.int8)))
    return edges.reshape(-1, 2).tolist()


def _entry_windows(n, data):
    """One stable group enters a shot whose original actors stay visible."""
    if n > 81 or any(len(t["visible"]) != 1 for t in data.values()):
        return None
    ranges = [t["visible"][0] for t in data.values()]
    starts = sorted({start for start, _ in ranges})
    if len(starts) != 2 or starts[0] or any(end != n for _, end in ranges):
        return None
    entry = starts[1]
    if entry < 9 or n - entry < 5:
        return None
    # The first chunk may only end on a 4k+1 boundary. Keep five decoded
    # frames as context for chunk two, without adding any padding to the shot.
    end = 1 + 4 * ((entry - 1) // 4)
    return [(0, end, 0), (end - 5, windows(n)[0][1] - end + 5, 5)]


def validate_actors(cfg):
    actors = cfg["actors"]
    if type(cfg.get("entry_split", False)) is not bool:
        raise ValueError("entry_split 必须是布尔值")
    if cfg.get("entry_split") and cfg.get("strategy", "auto") != "auto":
        raise ValueError("entry_split 仅支持 auto 策略")
    if cfg.get("matte_path", "both") not in ("both", "vae"):
        raise ValueError("matte_path 请选择 both 或 vae")
    if not 1 <= len(actors) <= 3:
        raise ValueError("仅支持 1–3 个角色")
    if len({a["slot"] for a in actors}) != len(actors) or len({a["id"] for a in actors}) != len(
        actors
    ):
        raise ValueError("id 和 slot 均不能重复")
    for a in actors:
        if a["slot"] not in SLOTS or not re.fullmatch(r"[\w-]{1,48}", a["id"]):
            raise ValueError("角色 id 仅用字母数字、中文、下划线或短横线，slot 用 red/green/blue")
        if a.get("color") and not re.fullmatch(r"#[0-9a-fA-F]{6}", a["color"]):
            raise ValueError("color 应为 #RRGGBB")
        if not 0.2 <= a.get("scale", 1.0) <= 4.0:
            raise ValueError("scale 超界")
        if a.get("head_region", "full") not in ("full", "dominant"):
            raise ValueError("head_region 请选择 full 或 dominant")
        if "arm_event" in a:
            event = a["arm_event"]
            if (
                not isinstance(event, dict)
                or event.get("side") not in ("left", "right")
                or not isinstance(event.get("text"), str)
                or not event["text"].strip()
            ):
                raise ValueError("arm_event 需要画面侧别 side 和已知动作描述 text")
        inset = a.get("matte_inset", 0)
        if inset != "auto" and (type(inset) is not int or not 0 <= inset <= 8):
            raise ValueError("matte_inset 应为 auto 或 0–8 的整数，按参考画布像素计")
    return actors


def sprite(a, root):
    file = (root / a["reference"]).resolve()
    img = cv.imdecode(np.fromfile(file, np.uint8), cv.IMREAD_UNCHANGED)
    if img is None or img.ndim != 3 or img.dtype != np.uint8 or img.shape[2] not in (3, 4):
        raise ValueError(f"{a['id']} 需要 8 位透明底或黑底单角色图")
    if "ref_crop" in a:
        x, y, w, h = a["ref_crop"]
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > img.shape[1] or y + h > img.shape[0]:
            raise ValueError("ref_crop 超出参考图")
        img = img[y : y + h, x : x + w]
    if img.shape[2] == 4 and img[..., 3].min() < 128:
        alpha = img[..., 3] >= 128
    else:
        alpha = img.max(-1) > 20
        if alpha.mean() > 0.99:
            raise ValueError(f"{a['id']} 请提供透明 PNG，或背景纯黑的角色图")
        # Preserve dark pupils and clothing entirely enclosed by the subject.
        pad = np.pad(alpha.astype(np.uint8), 1)
        cv.floodFill(pad, None, (0, 0), 2)
        alpha = pad[1:-1, 1:-1] != 2
    x, y, w, h = cv.boundingRect(alpha.astype(np.uint8))
    if min(w, h) < 8:
        raise ValueError(f"{a['id']} 参考图中未找到足够大的主体")
    valid = alpha[y : y + h, x : x + w]
    color = img[y : y + h, x : x + w, :3].copy()
    color[~valid] = 0
    return np.dstack((color, valid.astype(np.uint8) * 255))


def _head_columns(row, region):
    """Restrict the width estimate, without deleting hands from the motion mask."""
    if region == "dominant" and row.any():
        count, labels, stats, _ = cv.connectedComponentsWithStats(row.astype(np.uint8))
        if count > 2:
            # A hand and a face may connect through the torso below the band.
            # Only split within the band. A tie contains no evidence for a side.
            areas = stats[1:, cv.CC_STAT_AREA]
            largest = np.flatnonzero(areas == areas.max())
            if len(largest) == 1:
                return np.where(labels == 1 + largest[0])[1]
    return np.where(row)[1]


def arm_intervals(ids, actor):
    """Find a known side excursion of a mostly stationary, fully visible upper body.

    Use the *whole* upper band here. A disjoint hand excluded from head sizing
    is still meaningful motion. Decline ambiguous signals rather than captioning
    a long shot, a camera move or an entrance as a gesture.
    """
    n, h, w = ids.shape[:3]
    spans = np.full((n, 3), np.nan)
    for i, frame in enumerate(ids):
        slot = SLOTS[actor["slot"]]
        mask = cv.inRange(frame, slot, slot)
        count, lab, stats, _ = cv.connectedComponentsWithStats(mask)
        if count <= 1:
            continue
        part = 1 + int(np.argmax(stats[1:, 4]))
        top = int(stats[part, cv.CC_STAT_TOP])
        band = lab[top + int(0.07 * h) : top + int(0.21 * h)] == part
        cols = np.where(band)[1]
        if top < 0.02 * h or cols.size < 0.003 * w * h:
            continue
        left, right = np.percentile(cols, [3, 97])
        if left < 0.012 * w or right > 0.988 * w:
            continue
        spans[i] = [left, right, top]
    valid = np.isfinite(spans[:, 0])
    if valid.sum() < max(16, 0.9 * n):
        return []
    width = spans[:, 1] - spans[:, 0]
    base = np.nanmedian(width)
    if base < 0.09 * w:
        return []
    side = int(actor["arm_event"]["side"] == "right")
    edges = spans[valid & (width <= base * 1.08)]
    if len(edges) < 0.55 * n or np.ptp(np.percentile(edges[:, 2], [10, 90])) > 0.09 * h:
        return []
    center = np.median(edges, axis=0)
    if np.ptp(np.percentile(edges[:, :2].mean(axis=1), [10, 90])) > 0.38 * base:
        return []
    shift = (spans[:, side] - center[side]) * (1 if side else -1)
    active = valid & (width > base * 1.23) & (shift > base * 0.13)
    # Bridge a single uncertain measurement only when the track exists.
    active[1:-1] |= active[:-2] & active[2:] & valid[1:-1]
    return [(s, e) for s, e in intervals(active) if 4 <= e - s <= n * 0.45]


def analyse(ids, a, gray):
    _, h, w = ids.shape[:3]
    arr = (ids == SLOTS[a["slot"]]).all(axis=-1)
    tops, bounds, sizes = [], [], []
    limit = max(10, int(w * h * 0.0008))
    for m in arr:
        k, lab, stats, _ = cv.connectedComponentsWithStats(m.astype(np.uint8))
        if k > 1:
            j = 1 + int(np.argmax(stats[1:, 4]))
            m[:] = lab == j
        x, y, bw, bh = cv.boundingRect(m.astype(np.uint8))
        count = int(m.sum())
        if count < limit:
            m[:] = False
            y, count = h, 0
        bounds.append((x, y, bw, bh))
        tops.append(y)
        sizes.append(count)
    visible = np.array(sizes) > 0
    if not visible.any():
        raise ValueError(f"{a['id']} 未发现对应 ID 区域，检查 slot、时间偏移及掩码")
    # Head evidence band stays in camera space. A shoulder rising at the
    # bottom edge should not become a face just because it is the topmost pixel.
    band = min(h, int(np.percentile(np.array(tops)[visible], 10)) + h // 3)
    heads = arr[:, :band]
    scores, poses = [], []
    for i, head in enumerate(heads):
        x, y, bw, bh = bounds[i]
        if not sizes[i]:
            scores.append(0.0)
            poses.append(None)
            continue
        yy, xx = np.where(head)
        if not xx.size:
            score = 0.0
        else:
            edge = head[0].sum() / (np.ptp(xx) + 1) + (head[:, 0].sum() + head[:, -1].sum()) / (
                np.ptp(yy) + 1
            )
            iou = np.mean(
                [(head & m).sum() / (head | m).sum() for m in heads[max(i - 2, 0) : i + 3]]
            )
            detail = cv.Laplacian(gray[i][:band], cv.CV_32F)[head].var()
            score = xx.size * iou * (0.65 + 0.35 * min(1.0, math.sqrt(detail / 150))) / (1 + edge)
        scores.append(float(score))
        # Estimate reference scale separately from the visible actor's full extent.
        row = arr[i, y + int(0.07 * h) : min(y + int(0.21 * h), y + bh)]
        cols = _head_columns(row, a.get("head_region", "full"))
        if not cols.size:
            cols = np.where(arr[i])[1]
        lo, hi = np.percentile(cols, [3, 97])
        size = np.clip((hi - lo + 1) * 1.04, h * 0.19, h * 0.43)
        cx = (lo + hi) / 2
        if lo <= w * 0.01:
            cx = max(w * 0.018, hi - size * 0.47)
        elif hi >= w * 0.99:
            cx = min(w * 0.982, lo + size * 0.47)
        poses.append([float(cx / w), y / h, float(size / w)])
    best = int(np.argmax(scores)) if max(scores) > 0 else int(np.argmax(sizes))
    return {
        "visible": intervals(visible),
        "candidate": best,
        "scores": scores,
        "poses": poses,
        "sizes": sizes,
    }


def pose_for(track, frame):
    # Use nearby observations, but never reintroduce a person in an empty frame.
    p = track["poses"][frame]
    if p is None:
        raise ValueError(f"候选第 {frame} 帧没有对应角色编号")
    ps = [v for v in track["poses"][max(frame - 1, 0) : frame + 2] if v is not None]
    return np.median(ps, axis=0).tolist()


def layer(out, ids, ref, a, pose):
    h, w = ids.shape[:2]
    cx, top, size = pose
    if "layout" in a:
        cx, top, size = a["layout"]
    if not (0 <= cx <= 1 and -0.5 <= top < 1 and 0.01 <= size <= 1.2):
        raise ValueError(f"{a['id']} 角色参考位置无效")
    # Normalized coordinates relative to the alpha bounding rectangle.
    anchor, head_fraction = a.get("crown", [0.5, 0.0]), a.get("head_width", 0.46)
    if not 0.1 <= head_fraction <= 1 or not all(0 <= v <= 1 for v in anchor):
        raise ValueError("请检查 head_width 和 crown")
    target_w = int(np.clip(size * w / head_fraction * a.get("scale", 1.0), 16, w * 2))
    target_h = round(target_w * ref.shape[0] / ref.shape[1])
    if not 2 <= target_h <= h * 12:
        raise ValueError("参考图纵横比不合理")
    x, y = round(cx * w - anchor[0] * target_w), round(top * h - anchor[1] * target_h)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + target_w), min(h, y + target_h)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"{a['id']} 在参考图画幅外")
    # Undo premultiplication after interpolation to avoid a dark fringe.
    r = cv.resize(
        ref,
        (target_w, target_h),
        interpolation=cv.INTER_AREA if target_w < ref.shape[1] else cv.INTER_LINEAR,
    )
    crop = r[y0 - y : y1 - y, x0 - x : x1 - x]
    m = crop[..., 3] >= 128
    out[y0:y1, x0:x1][m] = np.clip(
        crop[..., :3][m].astype(np.float32) * (255.0 / crop[..., 3][m, None]), 0, 255
    ).astype(np.uint8)
    ids[y0:y1, x0:x1][m] = SLOTS[a["slot"]]


def _auto_inset(pic, mask):
    """Conservative pilot rule for a thin dark matte on a bright character."""
    region = mask.astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    gray = cv.cvtColor(pic, cv.COLOR_BGR2GRAY)
    rim = gray[region > cv.erode(region, kernel)]
    if rim.size < 64 or np.mean(rim < 40) < 0.75:
        return 0
    core = cv.erode(region, kernel, iterations=3)
    inner = gray[core > cv.erode(core, kernel)]
    if inner.size < 32 or np.mean(inner < 40) > 0.15:
        return 0
    return 3 if np.median(inner) - np.median(rim) >= 60 else 0


def _extend_matte(pic, mask, inset):
    """Replace the fringe in place, sampling only this actor's visible interior."""
    if not inset:
        return True
    core = cv.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=inset)
    if not core.any():
        return False
    core = core.astype(bool)
    # Pixel labels give each edge pixel a nearby interior donor, including
    # around overlaps. Never grow the actor's silhouette into another slot.
    _, labels = cv.distanceTransformWithLabels(
        (~core).astype(np.uint8), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL
    )
    colors = np.zeros((int(labels.max()) + 1, 3), dtype=pic.dtype)
    colors[labels[core]] = pic[core]
    rim = mask & ~core
    pic[rim] = colors[labels[rim]]
    return True


def make_ref(folder, name, wh, layout, actors, sprites, notes, preserve_vision=False):
    w, h = wh
    pic = np.zeros((h, w, 3), np.uint8)
    label = pic.copy()
    # Explicit layer overrides are useful when an actor stands behind another.
    order = sorted(
        (a for a in actors if a["id"] in layout),
        key=lambda a: a.get("layer", layout[a["id"]]["pose"][1]),
    )
    for a in order:
        layer(pic, label, sprites[a["id"]], a, layout[a["id"]]["pose"])
    applied = {}
    original = pic.copy() if preserve_vision else None
    for a in order:
        visible = (label == SLOTS[a["slot"]]).all(-1)
        frac = visible.mean()
        if not frac:
            raise ValueError(f"{a['id']} 在 {name} 完全被遮挡，请调整 layout、scale 或 layer")
        if frac < 0.01:
            notes.append(f"{name} 里的 {a['id']} 可见面积不足 1%，请检查摆位")
        inset = a.get("matte_inset", 0)
        if inset == "auto":
            inset = _auto_inset(pic, visible)
        if not _extend_matte(pic, visible, inset):
            notes.append(f"{name} 里的 {a['id']} 轮廓过窄，已跳过修边，请减小 matte_inset")
        elif inset:
            applied[a["id"]] = inset
    outputs = [(name + ".png", pic), (name + "_id.png", label)]
    if preserve_vision and applied:
        outputs.append((name + "_clip.png", original))
    for f, img in outputs:
        ok, encoded = cv.imencode(".png", img)
        if not ok:
            raise RuntimeError("参考图编码失败")
        encoded.tofile(folder / f)
    ref = dict(image=name + ".png", mask=name + "_id.png", placement=layout)
    if applied:
        ref["matte_fixes"] = applied
        if preserve_vision:
            ref["vision_image"] = name + "_clip.png"
    return ref


def _placement(track, frame):
    return dict(frame=int(frame), pose=pose_for(track, frame))


def plan(cfg, root, files, masks, actual, sprites=None):
    actors = validate_actors(cfg)
    strategy = cfg.get("strategy", "auto")
    if strategy not in ("auto", "single", "manual", "first_visible"):
        raise ValueError("strategy 请选择 auto、single、manual 或 first_visible")
    n = len(masks)
    cap = cv.VideoCapture(str(files / "drive.mp4"))
    gray = []
    try:
        for _ in range(n):
            ok, im = cap.read()
            if not ok:
                raise ValueError("无法读取驱动片")
            gray.append(
                cv.resize(
                    cv.cvtColor(im, cv.COLOR_BGR2GRAY),
                    (masks.shape[2], masks.shape[1]),
                    interpolation=cv.INTER_AREA,
                )
            )
    finally:
        cap.release()
    data = {a["id"]: analyse(masks, a, gray) for a in actors}
    if sprites is None:
        sprites = {a["id"]: sprite(a, root) for a in actors}
    notes, chunks = [], []
    for event in cfg.get("events", []):
        if not (0 <= event["start"] < event["end"] <= n):
            raise ValueError("event 范围必须在片内，结束帧不含")
    inferred = []
    for actor in actors:
        if "arm_event" in actor:
            spans = arm_intervals(masks, actor)
            if not spans:
                notes.append(f"{actor['id']} 缺少可靠的侧向抬臂时段，跳过动作提示")
            for begin, end in spans:
                inferred.append(
                    dict(actor=actor["id"], start=begin, end=end, text=actor["arm_event"]["text"])
                )
    split = _entry_windows(n, data) if cfg.get("entry_split") else None
    if cfg.get("entry_split") and not split:
        notes.append("未找到适用的单次稳定入场，沿用普通自动参考")
    timeline = split or windows(n, long_video=cfg.get("long_video", False))
    for j, (s, length, overlap) in enumerate(timeline):
        e = min(n, s + length)
        primary, aux, desc = {}, {}, []
        for a in actors:
            key = a["id"]
            t = data[key]
            seen = [i for i in range(s, e) if t["poses"][i] is not None]
            if not seen:
                continue
            first = seen[0]
            best = t["candidate"]
            if strategy == "manual" or (strategy == "single" and "keyframe" in a):
                best = a.get("keyframe", best)
                if not isinstance(best, int) or not 0 <= best < n:
                    raise ValueError("keyframe 必须是片内 0 起算帧号")
            elif strategy == "first_visible":
                best = first
            late = first > s
            weak = t["scores"][first] < 0.5 * t["scores"][t["candidate"]]
            part = f"{a.get('description', key)}"
            if late:
                part += f" enters from the {'left' if t['poses'][first][0] < 0.5 else 'right'} after {(first - s) / 15:.2f} seconds; absent before that"
            desc.append(part)
            # When comparing A to B keep *exactly* the same all-actor layout,
            # even for moving foreground actors whose best frame is later on.
            aux[key] = _placement(t, best if late or weak else first)
            if split:
                # Keep the first-frame layout stable across the join. Only
                # introduce the late subjects using their reliable candidate.
                primary[key] = _placement(t, best if late else 0)
            elif strategy == "single":
                primary[key] = aux[key]
            elif not late and not (weak and t["scores"][first] == 0):
                primary[key] = _placement(t, first)
            elif not late:
                notes.append(f"第 {j + 1} 窗开头 {key} 仅在下缘可见，优先使用补充参考，需复核遮挡")
        if not aux:
            raise ValueError("该窗口没有选中的人物，请裁掉空镜后再生成")
        if not primary:
            primary = aux.copy()
            notes.append("首帧无目标，主参考按入场后的构图生成，请检查提前入场")
        wh = actual["width"], actual["height"]
        refs = [
            make_ref(
                files,
                f"w{j}_main",
                wh,
                primary,
                actors,
                sprites,
                notes,
                preserve_vision=cfg.get("matte_path") == "vae",
            )
        ]
        if not split and strategy != "single" and aux != primary:
            refs.append(make_ref(files, f"w{j}_extra", wh, aux, actors, sprites, notes))
        style = cfg.get(
            "prompt",
            "Fixed camera. Replace the marked people with the supplied characters. Preserve the scene, motion and other people.",
        )
        specific = [
            v["text"] for v in cfg.get("events", []) if v["end"] > s + overlap and v["start"] < e
        ]
        specific.extend(
            dict.fromkeys(
                v["text"]
                for v in inferred
                if v["end"] > s + overlap and v["start"] < e and v["text"] not in specific
            )
        )
        prompt = " ".join([style, ". ".join(desc) + ".", *specific])
        chunks.append(dict(start=s, length=length, overlap=overlap, prompt=prompt, refs=refs))
    tracks = [
        {
            k: a[k]
            for k in ("id", "slot", "color", "description", "matte_inset", "head_region")
            if k in a
        }
        | {k: data[a["id"]][k] for k in ("visible", "candidate")}
        for a in actors
    ]
    result = dict(actors=tracks, windows=chunks, warnings=notes, strategy=strategy)
    if cfg.get("entry_split"):
        result["entry_split"] = bool(split)
    if inferred:
        result["inferred_events"] = inferred
    return result
