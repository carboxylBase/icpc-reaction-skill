"""Run Shortcast from any directory, without installing a global package."""
import json
from pathlib import Path
import subprocess
import sys


def main():
    from shortcast import __main__ as cli
    args = sys.argv[1:]
    if args and args[0] == "boxes":
        from shortcast.boxes import main as boxes
        return boxes(args[1:])
    if args and args[0] == "probe":
        import argparse
        from shortcast.media import probe
        parser = argparse.ArgumentParser(description="Inspect source metadata without a GPU")
        parser.add_argument("video", type=Path, nargs="+")
        rows = []
        for p in parser.parse_args(args[1:]).video:
            w, h, fps, n = probe(p)
            rows.append(dict(file=p.name, width=w, height=h, fps=fps, frames=n,
                             seconds=round(n / fps, 4), estimated_15fps_frames=round(n * 15 / fps)))
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    if args in ([], ["--help"], ["-h"]):
        print("Extra commands: probe VIDEO [VIDEO ...]  |  boxes CONFIG -o NEW_JSON [--anchor N]")
        args = ["--help"]
    return cli.main(args)


if __name__ == "__main__":
    try:
        main()
    except ModuleNotFoundError as exc:
        sys.exit(f"Missing dependency: {exc}. See scripts/requirements.txt.")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"Stopped: {exc}")
