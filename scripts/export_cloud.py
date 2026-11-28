"""把真实生成结果嵌入自包含 HTML，断网也可浏览、缩放及导出。"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/demo_cloud.json")
    parser.add_argument("--output", default="诗云展示.html")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cloud = json.loads((root / args.input).read_text())
    payload = json.dumps(cloud, ensure_ascii=False).replace("</", "<\\/")
    html = (root / "web/index.html").read_text().replace("__SHIYUN_CLOUD__", payload)
    (root / args.output).write_text(html, encoding="utf-8")
    print(root / args.output)


if __name__ == "__main__":
    main()
