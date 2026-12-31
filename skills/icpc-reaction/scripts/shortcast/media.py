"""Local media handling. Frame numbers always refer to the 15 fps shot."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

SLOTS = {"red": (0, 0, 255), "green": (0, 255, 0), "blue": (255, 0, 0)}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def binary():
    cmd = os.getenv("FFMPEG") or shutil.which("ffmpeg")
    if not cmd or not shutil.which(cmd):
        raise ValueError("找不到 FFmpeg，请设置 FFMPEG 环境变量为可执行文件路径")
    return str(cmd)


def ff(*args, data=None):
    cmd = [binary(), "-nostdin", "-v", "error", "-xerror", "-n", *map(str, args)]
    r = subprocess.run(cmd, input=data, capture_output=True, check=False)
    if r.returncode:
        raise RuntimeError("FFmpeg: " + r.stderr.decode(errors="replace")[-1600:])
    return r.stdout


def probe(path):
    c = cv.VideoCapture(str(path))
    try:
        w, h, fps, size = [
            c.get(i)
            for i in (
                cv.CAP_PROP_FRAME_WIDTH,
                cv.CAP_PROP_FRAME_HEIGHT,
                cv.CAP_PROP_FPS,
                cv.CAP_PROP_FRAME_COUNT,
            )
        ]
        if not c.isOpened() or min(w, h, fps, size) <= 0:
            raise ValueError(f"无法读取视频 {path}")
        return int(w), int(h), fps, int(size)
    finally:
        c.release()


def check_clip(path, frames, width=None, height=None):
    w, h, fps, n = probe(path)
    if n != frames or abs(fps - 15) > 0.01 or (width and width != w) or (height and height != h):
        raise ValueError(
            f"{path.name} 实际 {w}×{h}、{n} 帧、{fps:g} fps，期望 {width}×{height}、{frames} 帧、15 fps"
        )


def prepare_drive(src, dest, cfg, start, count, padded, width, height):
    sw, sh, fps, n = probe(src)
    roi = cfg.get("roi", [0, 0, sw, sh])
    if len(roi) != 4 or not all(isinstance(v, int) and v % 2 == 0 for v in roi):
        raise ValueError("roi 需要四个偶数，依次为左、上、宽、高")
    x, y, w, h = roi
    if x < 0 or y < 0 or min(w, h) < 32 or x + w > sw or y + h > sh:
        raise ValueError("roi 超出原视频或过小")
    if abs(w / h / (width / height) - 1) > 0.04:
        raise ValueError("roi 与输出比例差异超过 4%，请调整 width、height 或 roi")
    if (count + start - 1) / 15 >= n / fps + 1e-6:
        raise ValueError("所选时间超出原视频")
    # For exact 30->15 match the old tracker, which used even frames.
    step = round(fps / 15)
    resample = (
        f"select='not(mod(n,{step}))',setpts=N/(15*TB)"
        if step and abs(fps - step * 15) < 0.001
        else "fps=15:round=up"
    )
    filt = (
        f"{resample},trim=start_frame={start}:end_frame={start + count},"
        f"setpts=N/(15*TB),crop={w}:{h}:{x}:{y},scale={width}:{height}:flags=lanczos,"
        f"setsar=1,tpad=stop_mode=clone:stop={padded - count}"
    )
    ff(
        "-i",
        src,
        "-vf",
        filt,
        "-an",
        "-r",
        "15",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "12",
        "-preset",
        "veryfast",
        dest,
    )
    check_clip(dest, padded, width, height)
    return dict(
        roi=roi,
        fps=fps,
        width=sw,
        height=sh,
        frames=n,
        start=start,
        file=src.name,
        sha256=digest(src),
    )


def write_ids(path, masks, padded):
    h, w = masks.shape[1:3]
    if padded < len(masks):
        raise ValueError("ID 数量超出驱动长度")
    extra = np.repeat(masks[-1:], padded - len(masks), axis=0)
    ff(
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        15,
        "-i",
        "pipe:0",
        "-c:v",
        "ffv1",
        "-pix_fmt",
        "bgr0",
        "-an",
        "-fflags",
        "+bitexact",
        path,
        data=np.concatenate((masks, extra)).tobytes(),
    )
    check_clip(path, padded, w, h)


def read_ids(path, start, frames, actors, width, height):
    w, h, fps, n = probe(path)
    if (
        abs(fps - 15) > 0.01
        or start < 0
        or start + frames > n
        or abs((w / h) / (width / height) - 1) > 0.04
    ):
        raise ValueError("ID 视频必须是裁片同画幅的 15fps 视频，且覆盖所选帧，请核对 mask_start")
    c = cv.VideoCapture(str(path))
    bank = []
    slots = [a["slot"] for a in actors]
    try:
        for _ in range(start):
            if not c.grab():
                raise ValueError("ID 起点超出范围")
        for i in range(frames):
            ok, img = c.read()
            if not ok:
                raise ValueError(f"ID 视频在第 {i} 帧中断")
            img = cv.resize(img, (width // 2, height // 2), interpolation=cv.INTER_NEAREST_EXACT)
            # Reject mixed IDs. Reconstruct clipped RGB primaries from compressed previews.
            b = img.astype(np.int16)
            pure = b.max(-1) - b.min(-1) > 100
            winner = b.argmax(-1)
            out = np.full_like(img, 255)
            for slot in slots:
                color = SLOTS[slot]
                out[pure & (winner == color.index(255))] = color
            bank.append(out)
    finally:
        c.release()
    return np.stack(bank)


def tracking_preview(drive, masks, out):
    """Readable preview of the exact unpadded conditioning tracks."""
    n, h, w = masks.shape[:3]
    preview = np.empty_like(masks)
    cap = cv.VideoCapture(str(drive))
    try:
        for i, mask in enumerate(masks):
            ok, frame = cap.read()
            if not ok:
                raise ValueError("无法读取驱动片")
            base = cv.resize(frame, (w, h), interpolation=cv.INTER_AREA)
            mix = cv.addWeighted(base, 0.52, mask, 0.48, 0)
            fg = mask.min(-1) == 0
            rim = cv.morphologyEx(mask, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            base[fg] = mix[fg]
            edge = fg & (rim.max(-1) > 0)
            base[edge] = mask[edge]
            preview[i] = base
    finally:
        cap.release()
    ff(
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        15,
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        17,
        "-pix_fmt",
        "yuv420p",
        out,
        data=memoryview(preview).cast("B"),
    )
    check_clip(out, n, w, h)


def cut_render(src, out, offset, frames):
    w, h, fps, n = probe(src)
    if abs(fps - 15) > 0.01 or offset < 0 or offset + frames > n:
        raise ValueError("回放需要足够长的 15 fps 摄像头视频")
    if offset == 0 and frames == n and src.suffix.lower() == ".mp4":
        shutil.copyfile(src, out)
    else:
        ff(
            "-i",
            src,
            "-vf",
            f"trim=start_frame={offset}:end_frame={offset + frames},setpts=PTS-STARTPTS",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            12,
            "-pix_fmt",
            "yuv420p",
            out,
        )
    check_clip(out, frames, w, h)


def compose(src, render, out, manifest):
    """Return just the requested time range, keeping the full original frame outside the ROI."""
    s = manifest["source"]
    if digest(src) != s["sha256"]:
        raise ValueError("原视频与准备任务时的 SHA-256 不匹配")
    x, y, w, h = s["roi"]
    start, duration = s["start"] / 15, manifest["frames"] / 15
    rate = s["fps"]
    if out.exists():
        raise FileExistsError(f"拒绝覆盖 {out}")
    out.parent.mkdir(exist_ok=True, parents=True)
    whole = start == 0 and abs(s["frames"] / rate - duration) < 0.001
    with TemporaryDirectory(dir=out.parent) as td:
        tmp = Path(td) / "assembled.mp4"
        vf = (
            f"[1:v]setpts=PTS-STARTPTS,scale={w}:{h}:flags=lanczos,setsar=1[roi];"
            f"[0:v]setpts=PTS-STARTPTS[bg];[bg][roi]overlay={x}:{y}:eof_action=repeat[v]"
        )
        # Let the original video drive output cadence, including non-30fps inputs.
        ff(
            "-ss",
            f"{start:.9f}",
            "-t",
            f"{duration:.9f}",
            "-i",
            src,
            "-i",
            render,
            "-filter_complex",
            vf,
            "-map",
            "[v]",
            "-map",
            "0:a:0?",
            "-c:v",
            "libx264",
            "-crf",
            16,
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy" if whole else "aac",
            "-movflags",
            "+faststart",
            tmp,
        )
        ow, oh, ofps, on = probe(tmp)
        if (ow, oh) != (s["width"], s["height"]) or abs(on / ofps - duration) > 1.1 / rate:
            raise ValueError("回贴后的尺寸或时长与原片不匹配")
        tmp.replace(out)
