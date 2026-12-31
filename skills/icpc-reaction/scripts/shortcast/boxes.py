"""Draw SAM3 anchor boxes on the same 15 fps crop used by shortcast."""

import argparse
import json
import os
import sys
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv

from .media import SLOTS, load, prepare_drive, probe
from .planning import validate_actors, windows


def _frame(source, cfg, anchor):
    start = cfg.get("start", 0)
    width, height = cfg.get("width", 1024), cfg.get("height", 576)
    if any(type(v) is not int or v % 32 or not 64 <= v <= 2048 for v in (width, height)):
        raise ValueError("宽高须为 64 到 2048 之间的 32 倍数")
    if type(start) is not int or start < 0:
        raise ValueError("start 必须是非负帧号")
    count = cfg.get("frames")
    if count is None:
        _, _, fps, total = probe(source)
        count = round(total / fps * 15) - start
    if type(count) is not int:
        raise ValueError("frames 必须是整数")
    padded = sum(windows(count)[-1][:2])
    if type(anchor) is not int or not 0 <= anchor < count:
        raise ValueError(f"请用配置中的 anchor 或 --anchor 指定片内帧号 0–{count - 1}")
    with TemporaryDirectory() as tmp:
        drive = Path(tmp) / "drive.mp4"
        prepare_drive(source, drive, cfg, start, count, padded, width, height)
        cap = cv.VideoCapture(str(drive))
        try:
            for _ in range(anchor):
                if not cap.grab():
                    raise ValueError(f"无法定位第 {anchor} 帧")
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"无法读取第 {anchor} 帧")
            return image
        finally:
            cap.release()


def _select(image, actors, anchor):
    height, width = image.shape[:2]
    scale = min(1.0, 1200 / width, 700 / height)
    if scale < 1:
        image = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        height, width = image.shape[:2]
    print(f"片内第 {anchor} 帧。依次框住每名角色的可见部分，回车或空格确认，按 C 取消整次操作。")
    for i, actor in enumerate(actors, 1):
        slot = actor["slot"]
        title = f"Shortcast | frame {anchor} | {i}/{len(actors)} | {slot}"
        print(f"{i}/{len(actors)}  请框选 {actor['id']}（{slot}）", flush=True)
        try:
            x, y, w, h = cv.selectROI(title, image, showCrosshair=True, fromCenter=False)
        except (cv.error, AttributeError) as exc:
            raise RuntimeError(
                "无法打开选框窗口。请在有桌面的电脑使用带 GUI 的 opencv-python。"
            ) from exc
        finally:
            with suppress(cv.error, AttributeError):
                cv.destroyWindow(title)
        if w <= 0 or h <= 0:
            raise ValueError("已取消选框，未写入配置")
        actor["box"] = [x / width, y / height, w / width, h / height]
        cv.rectangle(image, (x, y), (x + w - 1, y + h - 1), SLOTS[slot], 2)


def _relocate(name, old, new):
    if old == new or Path(name).is_absolute():
        return name
    source = (old / name).resolve()
    try:
        return Path(os.path.relpath(source, new)).as_posix()
    except ValueError:  # On Windows, relative paths cannot cross drives.
        return source.as_posix()


def main(args=None):
    parser = argparse.ArgumentParser(
        prog="python -m shortcast.boxes", description="在裁好的 15 fps 片段中选框，生成新的跟踪配置"
    )
    parser.add_argument("config", type=Path, help="没有 mask 的配置 JSON")
    parser.add_argument("-o", "--out", type=Path, required=True, help="新配置路径，不覆盖已有文件")
    parser.add_argument("--anchor", type=int, help="覆盖配置中的 anchor，片内帧号从 0 开始")
    args = parser.parse_args(args)
    if args.out.exists():
        raise FileExistsError(f"配置已存在，请换一个输出路径 {args.out}")
    cfg = load(args.config)
    if cfg.get("mask"):
        raise ValueError("配置已指定 mask。选框只用于没有 mask 的跟踪任务。")
    actors = validate_actors(cfg)
    anchor = args.anchor if args.anchor is not None else cfg.get("anchor")
    old, new = args.config.resolve().parent, args.out.resolve().parent
    if sys.platform.startswith("linux") and not (
        os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")
    ):
        raise RuntimeError("当前环境没有图形桌面，请在有桌面的电脑上选框，或手填 box。")
    image = _frame((old / cfg["source"]).resolve(), cfg, anchor)
    _select(image, actors, anchor)
    cfg["anchor"] = anchor
    cfg["source"] = _relocate(cfg["source"], old, new)
    for actor in actors:
        actor["reference"] = _relocate(actor["reference"], old, new)
    text = json.dumps(cfg, ensure_ascii=False, indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(text + "\n")
    print(f"已保存 {len(actors)} 个角色框 {args.out}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("已取消选框")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, cv.error) as error:
        sys.exit(f"选框停止 · {error}")
