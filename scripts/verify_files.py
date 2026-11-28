"""核对当前交付目录的文件清单，以及已经放入 models 的训练权重。"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    manifest = json.loads((ROOT / "FILE_MANIFEST.json").read_text(encoding="utf-8"))
    errors = []
    for name, item in manifest["files"].items():
        path = ROOT / name
        if not path.is_file():
            errors.append(f"缺少文件：{name}")
        elif path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
            errors.append(f"文件已改变：{name}")
    models = json.loads((ROOT / "models/manifest.json").read_text(encoding="utf-8"))
    available = 0
    for name, item in models.items():
        path = ROOT / "models" / name
        if path.is_file():
            available += 1
            if digest(path) != item["sha256"]:
                errors.append(f"模型身份不一致：{name}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"文件校验通过：{len(manifest['files'])} 个交付文件，{available} 份已提供权重。")


if __name__ == "__main__":
    main()
