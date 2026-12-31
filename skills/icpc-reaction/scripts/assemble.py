"""Overlay ordered 15 fps camera takes on a matching 30 fps master. No model calls."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import shutil
from shortcast.media import ff, probe


def audio_hash(path):
    return ff("-i", path, "-map", "0:a:0", "-c:a", "copy", "-f", "hash", "-hash", "sha256", "-").decode().strip()


def assemble(plan, output, check_only=False):
    spec = json.loads(plan.read_text(encoding="utf-8-sig"))
    base = plan.resolve().parent
    def asset(name):
        src = (base / name).resolve()
        if not src.is_relative_to(base) or not src.is_file():
            raise ValueError(f"Missing input or path outside the plan folder: {name}")
        return src
    master = asset(spec["master"])
    W, H, rate, total = probe(master)
    if abs(rate - 30) > 1e-4 or not spec["clips"]:
        raise ValueError("Use a constant 30 fps master and one or more camera clips")
    x, y, w, h = spec["roi"]
    if (not all(type(v) is int and v % 2 == 0 for v in (x,y,w,h))
            or min(x,y) < 0 or min(w,h) <= 0 or x+w > W or y+h > H):
        raise ValueError("ROI must be an even rectangle inside the master")
    inputs = ["-threads", "4", "-i", master]
    filters, names = [], []
    length = 0
    for i, c in enumerate(spec["clips"], 1):
        clip = asset(c["file"])
        cw, ch, fps, n = probe(clip)
        if (abs(fps - 15) > 1e-4 or n != c["frames"]
                or abs(cw / ch / (w / h) - 1) > .04):
            raise ValueError(f"Clip must match the frame count, ROI aspect ratio and 15 fps: {clip}")
        length += n
        inputs.extend(["-threads", "2", "-i", clip])
        names.append(f"[c{i:02}]")
        filters.append(f"[{i}:v:0]settb=1/15,setpts=N,scale={w}:{h}:flags=lanczos,"
                       f"setsar=1,format=yuv420p{names[-1]}")
    if 2 * length != total:
        raise ValueError(f"Camera covers {2*length} master frames, expected {total}")
    count = spec.get("fade_intervals", 0)
    if type(count) is not int or not 0 <= count < total:
        raise ValueError("Invalid fade_intervals")
    fade = f",fade=type=out:start_frame={total-count-1}:nb_frames={count}" if count else ""
    filters += ["".join(names) + f"concat=n={len(names)}:v=1:a=0,settb=1/15,setpts=N,fps=30{fade}[cam]",
                f"[0:v:0][cam]overlay=x={x}:y={y}:shortest=1[v]"]
    original = audio_hash(master)
    print(f"{len(names)} clips | {W}x{H} | {total} frames at 30 fps | audio {original}")
    if check_only:
        return
    if output is None or output.suffix.lower() != ".mp4" or output.exists():
        raise ValueError("Choose a new .mp4 file with -o")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix="assembly-") as td:
        tmp = Path(td) / "assembled.mp4"
        ff(*inputs, "-filter_complex_threads", "4", "-filter_complex", ";".join(filters),
           "-map", "[v]", "-map", "0:a:0", "-map_metadata", "0", "-map_chapters", "0",
           "-c:a", "copy", "-c:v", "libx264", "-threads", "8", "-preset", "veryfast",
           "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp)
        if probe(tmp) != (W, H, 30.0, total) or audio_hash(tmp) != original:
            raise RuntimeError("Output metadata or encoded audio differs from the master")
        status = ff("-progress", "pipe:1", "-i", tmp, "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-")
        frames = [int(line.split(b"=")[1]) for line in status.splitlines() if line.startswith(b"frame=")]
        if not frames or frames[-1] != total:
            raise RuntimeError("Incomplete video decode")
        with tmp.open("rb") as src, output.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    print(f"Verified {output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("-o", "--output", type=Path)
    mode.add_argument("--check", action="store_true", help="Verify inputs only")
    a = p.parse_args()
    try:
        assemble(a.plan, a.output, a.check)
    except (KeyError, ValueError, OSError, RuntimeError, TypeError) as exc:
        p.exit(1, f"Assembly stopped: {exc}\n")
