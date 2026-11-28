"""重建一行安装所需文件的校验清单，不打包或复制训练资料。"""

import argparse
import json
from pathlib import Path
from install import RUNTIME_FILES, VERSION, fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    manifest = {"version": VERSION, "files": {name: fingerprint(args.root / name) for name in RUNTIME_FILES}}
    (args.root / "install-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"安装清单已更新：{len(manifest['files'])} 个运行文件。")


if __name__ == "__main__":
    main()
