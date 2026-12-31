"""Command-line interface for Shortcast."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import pipeline as runner
from .engine import Engine


def main(args=None):
    ap = argparse.ArgumentParser(
        prog="python -m shortcast", description="短镜头 SCAIL-2 角色替换，输入帧号按 15 fps 计算"
    )
    sub = ap.add_subparsers(dest="mode", required=True)
    for k, msg in [
        ("prepare", "只准备任务，可选 SAM3 跟踪"),
        ("run", "在线准备、生成一条、质检、回贴"),
        ("render", "只生成已准备的一个任务"),
        ("check", "核对服务端可用节点与模型，不推理"),
        ("replay", "用存档视频回测，不推理"),
        ("import", "导入外部模型输出做质检"),
        ("finish", "把已检查的结果贴回本地原片"),
        ("audit", "离线检查局部原画残留，输出 JSON，不改动任务"),
    ]:
        p = sub.add_parser(k, help=msg)
        if k in ("prepare", "run"):
            p.add_argument("config", type=Path)
            p.add_argument("-o", "--out", type=Path, dest="job", required=True, help="空闲的新目录")
        else:
            p.add_argument("job", type=Path)
        if k == "audit":
            p.add_argument("--joins", action="store_true", help="仅报告传入后窗的历史帧")
            p.add_argument("--prefix", type=Path, help="从 F0 到接缝前一帧的直出，配合 --joins")
        if k in ("run", "prepare", "render", "check"):
            p.add_argument(
                "--comfy", type=Path, required=k != "prepare", help="同一台电脑的 ComfyUI 根目录"
            )
            p.add_argument("--port", type=int, default=8188)
            p.add_argument(
                "--timeout",
                type=int,
                default=1800,
                help="等待单次任务的秒数，超时不会取消服务端队列",
            )
        if k in ("replay", "import"):
            p.add_argument("video", type=Path)
            p.add_argument("--offset", type=int, default=0, help="从模型视频中取片的起始帧号")
        if k in ("replay", "render", "import", "finish"):
            p.add_argument(
                "--source",
                type=Path,
                required=k == "finish",
                help="额外回贴到原视频，导出选中时间范围并保留音频",
            )
    a = ap.parse_args(args)
    job = a.job.resolve()
    backend = Engine(a.comfy, a.port, a.timeout) if getattr(a, "comfy", None) else None
    if a.mode == "audit":
        from .audit import audit, audit_joins

        if a.prefix and not a.joins:
            ap.error("--prefix requires --joins")
        data = audit_joins(job, a.prefix) if a.joins else audit(job)
        print(json.dumps(data, ensure_ascii=False, indent=2))
    elif a.mode in ("run", "prepare"):
        runner.prepare(a.config, job, backend)
        if a.mode == "run":
            runner.render(job, backend, runner.source_for(a.config))
    elif a.mode in ("render", "check"):
        runner.render(job, backend, getattr(a, "source", None), a.mode == "check")
    elif a.mode == "finish":
        runner.finish(job, a.source)
    else:
        runner.import_video(job, a.video, a.offset, a.source, a.mode == "replay")


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as e:
        print(f"任务停止 · {e}", file=sys.stderr)
        raise SystemExit(1)
