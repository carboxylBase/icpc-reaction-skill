"""Prepare a history or reference trial offline, keeping the original output cuts."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv

from .graph import build_graph
from .media import dump
from .pipeline import inspect_job, report
from .planning import intervals, validate_actors
from .propose import _blocked_frames, _measure, _span


def _preview(manifest):
    return build_graph(manifest, "shortcast_preview", "shortcast_preview")


def _fixed(manifest, actors):
    """Keep one complete reference pair, including separate CLIP input when present."""
    windows = manifest["windows"]
    if len(actors) != 1 or actors[0].get("visible") != [[0, manifest["frames"]]]:
        raise ValueError("Fixed reference requires one continuously visible actor")
    if any(len(w["refs"]) != 1 for w in windows):
        raise ValueError("Fixed reference requires a single reference per window")
    refs = windows[0]["refs"]

    def key(ref):
        # Distinct window filenames may already contain identical input pixels.
        names = (ref["image"], ref["mask"], ref.get("vision_image", ref["image"]))
        return tuple(manifest["assets"][name] for name in names)

    changed = [w["start"] + w["overlap"] for w in windows[1:] if key(w["refs"][0]) != key(refs[0])]
    if not changed:
        raise ValueError("All windows already have the same reference")
    keep = {"drive.mp4", "ids.mkv", refs[0]["image"], refs[0]["mask"]}
    if "vision_image" in refs[0]:
        keep.add(refs[0]["vision_image"])
    return dict(
        manifest,
        windows=[dict(w, refs=refs) for w in windows],
        assets={name: manifest["assets"][name] for name in sorted(keep)},
        history_trial=dict(mode="fixed", changed=changed),
        warnings=[
            *manifest.get("warnings", []),
            "固定为首窗参考，五帧历史不变。请复核后窗位置与动作。",
        ],
    )


def _trial(job, manifest, mode, protected):
    if mode not in ("peak", "last", "fixed"):
        raise ValueError("Expected peak, last or fixed")
    _preview(manifest)  # Validate the original offsets, graph inputs and seed range.
    n = manifest["frames"]
    windows = manifest["windows"]
    if manifest.get("long_video") is not True or not 151 <= n <= 901 or manifest["fps"] != 15:
        raise ValueError("Expected a long take of 151–901 frames at 15 fps")
    if not manifest.get("carry_history", True) or any(w["overlap"] != 5 for w in windows[1:]):
        raise ValueError("Every join must already carry five history frames")
    if (
        manifest["padded"] != n + (1 - n) % 4
        or windows[-1]["start"] + windows[-1]["length"] != manifest["padded"]
    ):
        raise ValueError("Windows must cover exactly the padded length")

    actors = validate_actors(manifest)
    if mode == "fixed":
        if protected:
            raise ValueError("The fixed reference trial does not support --protect")
        return _fixed(manifest, actors)
    visibility, motion, size = _measure(job, manifest, actors)
    blocked = _blocked_frames(n, visibility, motion, protected)
    scores = {}
    for w in windows[1:]:
        cut = w["start"] + 5
        # Score only complete neighborhoods of real frames, never padded tails.
        if cut + 3 <= n and not blocked[cut - 5 : cut + 3].any():
            local = motion[cut - 5 : cut + 2]
            scores[cut] = (motion[cut - 1] + sum(local) / 7) / 2
    if not scores:
        raise ValueError("No eligible join with eight unprotected real frames")
    # Iteration order breaks ties in favor of the earliest cut.
    changed = [max(scores, key=scores.get)] if mode == "peak" else list(scores)
    plan = []
    for w in windows:
        cut = w["start"] + w["overlap"]
        if cut in changed:
            # Move the drive start and shorten the decoded window by the same
            # amount. Both the first retained frame and the window end stay fixed.
            w = dict(w, start=cut - 1, length=w["length"] - 4, overlap=1)
        plan.append(w)
    trial = dict(
        mode=mode,
        changed=changed,
        protected=intervals(blocked),
        motion_size=list(size),
        eligible=[dict(cut=c, score=value) for c, value in scores.items()],
    )
    notice = "单帧历史试验，仅传递接缝前最后一帧的位置为 " + "、".join(f"F{c}" for c in changed)
    return dict(
        manifest,
        windows=plan,
        history_trial=trial,
        warnings=[*manifest.get("warnings", []), notice],
    )


def prepare_history(job: Path, output: Path, *, mode: str, protected=()) -> dict:
    """Create an independent renderable job without starting or contacting ComfyUI."""
    job = job.resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new job directory: {output}")
    output = output.resolve()
    if job in output.parents:
        raise ValueError("The new job must be outside the original job directory")
    manifest = _trial(job, inspect_job(job), mode, protected)
    graph = _preview(manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a checked, complete job. Never copy old results or receipts.
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / output.name
        files = stage / "files"
        files.mkdir(parents=True)
        for name in manifest["assets"]:
            shutil.copyfile(job / "files" / name, files / name)
        dump(stage / "manifest.json", manifest)
        dump(stage / "prompt.json", {"prompt": graph})
        inspect_job(stage)
        report(stage, manifest)
        stage.rename(output)
    return manifest


def main(args=None):
    parser = argparse.ArgumentParser(prog="python -m shortcast.history", description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--mode",
        choices=("peak", "last", "fixed"),
        required=True,
        help="Shorten history at the busiest or all eligible joins, or fix the first reference",
    )
    parser.add_argument(
        "--protect",
        metavar="START:END",
        type=_span,
        action="extend",
        nargs="+",
        default=[],
        help="Zero-based half-open intervals to keep on five frames",
    )
    options = parser.parse_args(args)
    try:
        result = prepare_history(
            options.job, options.output, mode=options.mode, protected=options.protect
        )
    except (OSError, ValueError, TypeError, KeyError, cv.error) as exc:
        parser.error(str(exc))
    label = "改用首窗参考的接缝" if options.mode == "fixed" else "仅使用末一帧的接缝"
    print(label, result["history_trial"]["changed"])
    print("已离线准备，尚未提交生成任务", options.output / "review.html")


if __name__ == "__main__":
    main()
