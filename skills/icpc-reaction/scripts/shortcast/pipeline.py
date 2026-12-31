"""Prepare portable inputs, submit at most one render, review and reassemble."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from uuid import uuid4

from .engine import Engine
from .graph import build_graph, control_files
from .media import (
    binary,
    check_clip,
    compose,
    cut_render,
    digest,
    dump,
    load,
    prepare_drive,
    probe,
    read_ids,
    tracking_preview,
    write_ids,
)
from .planning import plan, sprite, validate_actors, windows
from .quality import review_clip
from .residual import residual_flags
from .tracking import track


def report(job, manifest, outcome=None):
    from .report import write_report

    write_report(job, manifest, outcome)


def source_for(config):
    return (config.parent / load(config)["source"]).resolve()


def _batch(engine, label):
    prefix = "shortcast_" + label + "_" + uuid4().hex[:16]
    folder = engine.input / prefix
    folder.mkdir(exist_ok=False, parents=True)
    return prefix, folder


def prepare(config: Path, job: Path, engine: Engine | None = None):
    cfg = load(config)
    root = config.resolve().parent
    src = (root / cfg["source"]).resolve()
    actors = validate_actors(cfg)
    start = cfg.get("start", 0)
    width, height = cfg.get("width", 1024), cfg.get("height", 576)
    if any(type(v) is not int or v % 32 or v < 64 or v > 2048 for v in [width, height]):
        raise ValueError("本工具要求宽高为 64 到 2048 之间的 32 倍数")
    if type(start) is not int or start < 0:
        raise ValueError("start 必须是非负帧号")
    count = cfg.get("frames")
    if count is None:
        _, _, fps, source_n = probe(src)
        count = round(source_n / fps * 15) - start
    if type(count) is not int:
        raise ValueError("frames 必须是整数")
    long_video = cfg.get("long_video", False)
    timeline = windows(count, long_video=long_video)
    padded = sum(timeline[-1][:2])
    if not cfg.get("mask") and engine is None:
        raise ValueError(
            "离线准备需要 mask 文件。配置中无 mask 时，请给 box、anchor 和 --comfy 以运行跟踪"
        )
    if not cfg.get("mask") and not all(a.get("box") for a in actors):
        raise ValueError("没有 mask 时需为每人提供 box")
    if not cfg.get("mask") and (
        type(cfg.get("anchor")) is not int or not 0 <= cfg["anchor"] < count
    ):
        raise ValueError("没有 mask 时请设置片内共同清晰帧 anchor")
    if cfg.get("strategy", "auto") not in ("auto", "manual", "first_visible", "single"):
        raise ValueError("未知的参考策略")
    if type(cfg.get("steps", 6)) is not int or not 1 <= cfg.get("steps", 6) <= 50:
        raise ValueError("短片工具仅支持 1–50 步")
    if type(cfg.get("seed", 9216)) is not int or not (
        0 <= cfg.get("seed", 9216) <= 2**64 - max(2, len(timeline))
    ):
        raise ValueError("seed 无效")
    for ev in cfg.get("events", []):
        if not (0 <= ev["start"] < ev["end"] <= count and isinstance(ev["text"], str)):
            raise ValueError("事件需要片内起止帧号和文本")
    if job.exists():
        raise FileExistsError(f"请指定新的任务目录，已有 {job}")
    for a in actors:
        if not (root / a["reference"]).is_file():
            raise ValueError(f"找不到参考文件 {a['reference']}")
    if cfg.get("mask") and not (root / cfg["mask"]).is_file():
        raise ValueError("找不到 mask 文件")
    sprites = {a["id"]: sprite(a, root) for a in actors}
    files = job / "files"
    files.mkdir(parents=True, exist_ok=False)
    drive = files / "drive.mp4"
    actual = prepare_drive(src, drive, cfg, start, count, padded, width, height)
    if cfg.get("mask"):
        mask = root / cfg["mask"]
        off = cfg.get("mask_start", start)
    else:
        pre, folder = _batch(engine, "sam")
        mask = track(drive, actors, cfg["anchor"], count, folder, pre, engine.run_graph, binary())
        off = 0
    labels = read_ids(mask, off, count, actors, width, height)
    write_ids(files / "ids.mkv", labels, padded)
    tracking_preview(drive, labels, job / "tracks.mp4")
    m = dict(
        version=1,
        width=width,
        height=height,
        fps=15,
        frames=count,
        padded=padded,
        screen_faces=cfg.get("screen_faces", True),
        steps=cfg.get("steps", 6),
        seed=cfg.get("seed", 9216),
        models=cfg.get("models", {}),
        source=actual,
    )
    if long_video:
        m["long_video"] = True
    m.update(plan(cfg, root, files, labels, m, sprites))
    m["assets"] = {p.name: digest(p) for p in sorted(files.iterdir())}
    # A complete API graph for offline inspection, never executed from untrusted input.
    graph = build_graph(m, "shortcast_preview", "shortcast_preview")
    dump(job / "prompt.json", {"prompt": graph})
    dump(job / "manifest.json", m)
    report(job, m)
    print(f"已准备 {count} 帧，{len(m['windows'])} 窗，策略 {m['strategy']}，生成任务尚未提交")
    for a in m["actors"]:
        print(a["id"], "可见区间", a["visible"], "候选帧", a["candidate"])
    print(job / "review.html")
    return m


def inspect_job(job):
    m = load(job / "manifest.json")
    if m.get("version") != 1:
        raise ValueError("不支持的任务版本")
    expected = {"drive.mp4", "ids.mkv", *control_files(m)}
    for win in m["windows"]:
        for ref in win["refs"]:
            expected.update((ref["image"], ref["mask"]))
            if "vision_image" in ref:
                expected.add(ref["vision_image"])
    if set(m["assets"]) != expected:
        raise ValueError("任务文件列表不一致，请重新准备")
    base = (job / "files").resolve()
    for name, sha in m["assets"].items():
        p = base / name
        if name != p.name or p.resolve().parent != base or digest(p) != sha:
            raise ValueError(f"输入文件校验失败 {name}")
    for video, ids in {("drive.mp4", "ids.mkv"), control_files(m)}:
        check_clip(base / video, m["padded"], m["width"], m["height"])
        check_clip(base / ids, m["padded"], m["width"] // 2, m["height"] // 2)
    return m


def _check_output_free(job):
    if any(
        (job / n).exists() for n in ("submission.json", "result.mp4", "quality.json", "final.mp4")
    ):
        raise FileExistsError("已有提交记录或成品，已阻止重复计费或覆盖。新对照组请新建任务目录")


def render(job, engine, src=None, check=False):
    m = inspect_job(job)
    if check:
        engine.check(build_graph(m, "shortcast_preview", "shortcast_preview"))
        print("服务端节点和模型名称检查通过，未提交任务")
        return
    _check_output_free(job)
    if src and digest(src) != m["source"]["sha256"]:
        raise ValueError("原片校验失败")
    prefix, folder = _batch(engine, "render")
    graph = build_graph(m, prefix, prefix)
    for name in m["assets"]:
        shutil.copyfile(job / "files" / name, folder / name)
    # A broken connection does not imply the remote queue rejected a request.
    # Acquire this marker before POST. Resume from a saved output via 'import'.
    submission = job / "submission.json"
    record = {"prefix": prefix}

    def lock():
        record["submitted_at"] = time.time()
        with submission.open("x", encoding="utf-8") as fp:
            json.dump(record, fp)

    def record_id(pid):
        dump(submission, record | {"prompt_id": pid})

    t0 = time.monotonic()
    result = engine.run_graph(graph, before_submit=lock, on_submitted=record_id)
    elapsed = round(time.monotonic() - t0, 2)
    check_clip(result, m["frames"], m["width"], m["height"])
    shutil.copyfile(result, job / "result.mp4")
    return evaluate(job, m, "render", src, elapsed)


def evaluate(job, m, mode, src=None, elapsed=None):
    path = job / "result.mp4"
    check_clip(path, m["frames"], m["width"], m["height"])
    data = review_clip(job / "files" / "drive.mp4", job / "files" / "ids.mkv", path, m)
    data["face_screened"] = False
    if m.get("screen_faces", True):
        try:
            data["flags"].extend(residual_flags(job / "files" / "ids.mkv", path, m))
            data["flags"].sort(key=lambda f: (f["start"], f["actor"], f["reason"]))
            data["face_screened"] = True
        except (RuntimeError, AttributeError) as exc:
            data["warnings"].append(f"未进行人脸筛查，请人工检查。{exc}")
    data.update(mode=mode, sha256=digest(path), seconds_including_queue=elapsed)
    dump(job / "quality.json", data)
    if src:
        compose(src, path, job / "final.mp4", m)
    report(job, m, data)
    print(f"{mode} 已检查 {m['frames']} 帧，{len(data['flags'])} 处待复核。{job / 'review.html'}")
    return data


def import_video(job, video, offset=0, src=None, replay=False):
    m = inspect_job(job)
    if replay:
        _check_output_free(job)
    if any((job / n).exists() for n in ("result.mp4", "quality.json", "final.mp4")):
        raise FileExistsError("任务中已有结果，不覆盖")
    w, h, *_ = probe(video)
    if (w, h) != (m["width"], m["height"]):
        raise ValueError(f"导入需要 {m['width']}×{m['height']} 的摄像头原始结果")
    if src and digest(src) != m["source"]["sha256"]:
        raise ValueError("原片校验失败")
    cut_render(video, job / "result.mp4", offset, m["frames"])
    return evaluate(job, m, "replay" if replay else "import", src)


def finish(job, src):
    m = inspect_job(job)
    data = load(job / "quality.json")
    if digest(job / "result.mp4") != data["sha256"]:
        raise ValueError("待回贴视频不是已检查版本")
    compose(src, job / "result.mp4", job / "final.mp4", m)
    report(job, m, data)
    print(job / "final.mp4")
