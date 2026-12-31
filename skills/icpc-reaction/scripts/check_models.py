"""离线检查此 Skill 使用的 ComfyUI 默认权重路径，不下载或加载模型。"""

import argparse
import hashlib
import json
import re
import stat
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "references" / "models.json"
KEYS = {"unet", "dpo", "lightx2v", "clip", "clip_vision", "vae", "sam"}


def read_models():
    data = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    items = data["models"]
    if data["schema_version"] != 1 or not isinstance(items, list) or len(items) != len(KEYS):
        raise ValueError("需要版本 1 的完整七项清单")
    if {m["key"] for m in items} != KEYS:
        raise ValueError("模型名不全或重复")
    for m in items:
        path = m["comfy_path"]
        if not re.fullmatch(r"models/[a-z_]+/[A-Za-z0-9_.-]+\.safetensors", path):
            raise ValueError(f"模型路径无效 {path!r}")
        if Path(path).name != m["filename"] or m["optional"] is not (m["key"] == "sam"):
            raise ValueError(f"文件名或可选标记错误 {path}")
        if type(m["size_bytes"]) is not int or m["size_bytes"] <= 0:
            raise ValueError(f"字节数无效 {path}")
        if not re.fullmatch(r"[a-f0-9]{64}", m["sha256"]):
            raise ValueError(f"SHA-256 无效 {path}")
    return items


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check(root, model, verify_hash):
    rel = model["comfy_path"]
    path = root / rel
    try:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            return "路径不是普通文件"
        expected = model["size_bytes"]
        if info.st_size != expected:
            return f"大小不符，实际 {info.st_size:,} 字节，预期 {expected:,} 字节"
        if verify_hash:
            actual = file_digest(path)
            if actual != model["sha256"]:
                return f"SHA-256 不符，实际 {actual}，预期 {model['sha256']}"
    except FileNotFoundError:
        return "文件缺失"
    except OSError as exc:
        return f"无法读取，{exc}"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comfy", metavar="COMFYUI", type=Path, help="ComfyUI 根目录，内有 models")
    parser.add_argument("--with-sam", action="store_true", help="同时检查框选跟踪用的 SAM 3.1")
    parser.add_argument("--sha256", action="store_true", help="逐块读取文件并校验完整 SHA-256")
    args = parser.parse_args()
    root = args.comfy.expanduser()
    if not root.is_dir():
        parser.error("请提供存在的 ComfyUI 根目录")
    try:
        models = [m for m in read_models() if args.with_sam or not m["optional"]]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"无法使用 references/models.json 清单，{exc}")
    mode = "字节数与 SHA-256" if args.sha256 else "文件与字节数（未校验 SHA-256）"
    print(f"离线检查 {len(models)} 项 · {mode}", flush=True)
    failures = 0
    for m in models:
        error = check(root, m, args.sha256)
        failures += int(error is not None)
        print(f"[{'失败' if error else '通过'}] {m['comfy_path']}  {error or ''}".rstrip(), flush=True)
    print(f"通过 {len(models) - failures}/{len(models)} 项。")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
