"""Replay the original edit using the supplied title layers, without fonts or a GPU."""
from pathlib import Path
import argparse
import hashlib
import os
import shutil
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
# Original 30 fps source, inclusive start, exclusive end in master-film order.
CUTS = [
    ("7455", 3, 486), ("8496", 15, 633), ("8569", 15, 494),
    ("9539", 3, 158), ("9539", 1914, 2073), ("9539", 2926, 3025),
    ("9539", 3754, 4206), ("11496", 3, 176), ("11496", 458, 1195),
    ("11496", 1461, 1660),
]


def render(out):
    if out.exists() or out.suffix.lower() != ".mp4":
        raise ValueError("Choose a new .mp4 file")
    cmd = [os.environ.get("FFMPEG") or shutil.which("ffmpeg") or "ffmpeg",
           "-nostdin", "-hide_banner", "-loglevel", "error", "-n", "-filter_complex_threads", "4"]
    for i, (src, start, end) in enumerate(CUTS):
        extra = 0 if i == len(CUTS) - 1 else 3
        cmd.extend(["-threads", "2", "-ss", str(start/30), "-t", str((end-start+extra)/30+.04),
                    "-i", str(HERE/"raw"/(src+".mp4"))])
    for i in range(10,35):
        cmd.extend(["-threads","1","-framerate","30","-i",str(HERE/"titles"/f"s{i}.png")])
    titles = HERE/"titles"
    cmd.extend(["-f","ffmetadata","-i",str(titles/"chapters.txt"),
                "-filter_complex_script",str(titles/"graph.txt"),"-map","[out]","-map","[sound]",
                "-map_metadata","35","-map_chapters","35","-c:v","libx264","-threads","10",
                "-preset","veryfast","-crf","17","-pix_fmt","yuv420p","-colorspace","smpte170m",
                "-g","60","-c:a","aac","-b:a","192k","-movflags","+faststart"])
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as td:
        dest = Path(td)/"master.mp4"
        subprocess.run(cmd + [str(dest)], check=True)
        subprocess.run([cmd[0], "-nostdin","-v","error","-xerror","-i",str(dest),"-f","null","-"],check=True)
        def digest(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()
        print("File SHA-256:",digest(dest))
        print("Matches archived bytes:",digest(dest) == digest(HERE/"master.mp4"))
        with dest.open("rb") as src, out.open("xb") as dst:
            shutil.copyfileobj(src,dst)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("-o","--output",type=Path,required=True)
    render(p.parse_args().output)
