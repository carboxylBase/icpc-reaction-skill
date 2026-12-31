"""Controlled short A/B pilot. Without --submit this is a CPU-only validation."""

import argparse
import sys
from pathlib import Path

from .engine import Engine
from .media import check_clip, digest, dump, load
from .pipeline import inspect_job, render


def validate(first, second):
    a, b = inspect_job(first), inspect_job(second)
    if "shoulder_trial" in a or "shoulder_trial" in b:
        raise ValueError("The reference-only pilot requires unmodified motion inputs")
    if a["strategy"] != "single" or b["strategy"] not in ("auto", "manual"):
        raise ValueError("A 应为 single，B 应为 auto 或 manual")
    for name in (
        "source",
        "fps",
        "width",
        "height",
        "steps",
        "actors",
        "seed",
        "models",
        "frames",
        "padded",
        "screen_faces",
    ):
        if a.get(name) != b.get(name):
            raise ValueError(f"对照组中 {name} 不一致")
    for name in ("drive.mp4", "ids.mkv"):
        if a["assets"][name] != b["assets"][name]:
            raise ValueError(f"{name} 必须完全相同")
    if len(a["windows"]) != 1 or len(b["windows"]) != 1 or a["frames"] > 81:
        raise ValueError("小额预实验要求每组只有一个窗口")
    aw, bw = a["windows"][0], b["windows"][0]
    for name in ("start", "length", "overlap", "prompt"):
        if aw[name] != bw[name]:
            raise ValueError(f"对照组中 {name} 不一致")
    if len(aw["refs"]) != 1 or len(bw["refs"]) != 2:
        raise ValueError("每组应分别有 1、2 张参考图")
    for part in ("image", "mask"):
        one = a["assets"][aw["refs"][0][part]]
        main, extra = [b["assets"][ref[part]] for ref in bw["refs"]]
        if one != extra or main == extra:
            raise ValueError("A 的单图应与 B 的补充参考一致，B 的主图须不同")
    print(
        f"配对通过 · {a['width']}×{a['height']} · {a['frames']} 帧 · {a['steps']} 步 · 种子 {a['seed']}"
    )
    return a, b


def result(job, m):
    q = load(job / "quality.json")
    if q["mode"] != "render" or digest(job / "result.mp4") != q["sha256"]:
        raise ValueError("只接受本任务的生成记录，禁止将历史回放当作实验数据")
    check_clip(job / "result.mp4", m["frames"], m["width"], m["height"])
    totals = {}
    for row in q["flags"]:
        actor = totals.setdefault(row["actor"], {})
        key = row["reason"]
        actor[key] = actor.get(key, 0) + row["end"] - row["start"]
    return {
        "strategy": m["strategy"],
        "result_sha256": q["sha256"],
        "seconds_including_queue": q["seconds_including_queue"],
        "flagged_frames_by_actor_and_reason": totals,
        "warnings": q["warnings"],
    }


def pilot(a, b, engine):
    items = list(zip([a, b], validate(a, b)))
    # Inspect *both* groups first. Never use an unverified partial run as a baseline.
    for job, m in items:
        if (job / "quality.json").exists():
            result(job, m)
        elif any((job / f).exists() for f in ["submission.json", "result.mp4", "final.mp4"]):
            raise ValueError(f"{job} 有未完成的任务，检查原队列。禁止自动重试")
        else:
            render(job, engine, check=True)
    results = []
    for job, m in items:
        if not (job / "quality.json").exists():
            render(job, engine)
        results.append(result(job, m))
    dump(b / "comparison.json", {"seed": items[0][1]["seed"], "arms": results})
    print(b / "comparison.json")
    print("请盲看动作、遮挡和残留。告警帧数不能直接判定哪一组更好。")
    return results


def main():
    p = argparse.ArgumentParser(description="限单窗的双组对照。默认只在本地校验")
    p.add_argument("single", type=Path)
    p.add_argument("dual", type=Path)
    p.add_argument("--submit", action="store_true", help="明确向本机 ComfyUI 提交，最多两条")
    p.add_argument("--comfy", type=Path)
    p.add_argument("--port", type=int, default=8188)
    p.add_argument("--timeout", type=int, default=1800)
    a = p.parse_args()
    if not a.submit:
        validate(a.single, a.dual)
        print("离线检查完成，没有提交任务")
        return
    if not a.comfy:
        p.error("--submit 需要 --comfy")
    pilot(a.single, a.dual, Engine(a.comfy, a.port, a.timeout))


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as e:
        print(f"对照停止 · {e}", file=sys.stderr)
        raise SystemExit(1)
