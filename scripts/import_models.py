"""从已有权重目录导入模型，先按 manifest.json 核对内容。"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="已有 models 目录")
    parser.add_argument("--all", action="store_true", help="导入所有对照模型，供重建 notebook")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "models/manifest.json").read_text(encoding="utf-8"))
    names = list(manifest) if args.all else ["shiyun.pt"]
    # 先核对全部输入，再写入目标；避免输错目录时得到不完整的模型集合。
    for name in names:
        path = args.source / name
        if not path.is_file():
            parser.error(f"缺少 {path}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != manifest[name]["sha256"]:
            parser.error(f"{name} 的 SHA-256 与清单不一致")
    for name in names:
        source, target = args.source / name, ROOT / "models" / name
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)
        print(f"已核对：models/{name}")


if __name__ == "__main__":
    main()
