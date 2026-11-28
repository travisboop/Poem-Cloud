"""下载固定版本的唐宋诗，保留真实句界，生成可复现的数据划分。

不按固定长度切碎长诗。先将繁体转为简体，再按完整诗文去重；
词表只由训练集统计，验证/测试中的新字保留为 UNK 并单独计数。
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
from opencc import OpenCC

REPOSITORY = "chinese-poetry/chinese-poetry"
REVISION = "b8594f81a89752241442f2ce267d6f66f96704ee"
SPECIALS = ["<PAD>", "<BOS>", "<UNK>", "<MASK>"]
CJK = re.compile(r"^[\u3400-\u4dbf\u4e00-\u9fff]+$")


def fetch(url: str, destination: Path) -> None:
    """有界重试；原子写入，避免中断后把半个 JSON 当成成功下载。"""
    if destination.exists() and destination.stat().st_size:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            request = Request(url, headers={"User-Agent": "Shiyun-coursework/1.0"})
            with urlopen(request, timeout=90) as response:
                payload = response.read()
            temp = destination.with_suffix(destination.suffix + ".part")
            temp.write_bytes(payload)
            temp.replace(destination)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def download(root: Path, workers: int) -> list[Path]:
    """只下载上游诗正文文件及许可证，不下载整个仓库的其他资源。"""
    tree_path = root / "upstream_tree.json"
    fetch(f"https://api.github.com/repos/{REPOSITORY}/git/trees/{REVISION}?recursive=1", tree_path)
    tree = json.loads(tree_path.read_text())
    if tree.get("truncated"):
        raise RuntimeError("GitHub 文件树被截断，不能据此声称语料下载完整。")
    names = sorted(item["path"] for item in tree["tree"]
                   if re.fullmatch(r"全唐诗/poet\.(tang|song)\.\d+\.json", item["path"]))
    if not names:
        raise RuntimeError("固定版本中没有找到唐宋诗正文文件。")
    fetch(f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/LICENSE", root / "LICENSE")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        jobs = {executor.submit(fetch,
                    f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{quote(name)}",
                    root / name): name for name in names}
        for done, job in enumerate(as_completed(jobs), 1):
            job.result()
            if done % 20 == 0 or done == len(names):
                print(f"download {done}/{len(names)}", flush=True)
    return [root / name for name in names]


def poem_lines(paragraphs: list[str], converter: OpenCC) -> list[str] | None:
    """仅接受没有异体注解、缺字符号的完整等长诗；不静默删除异常字。"""
    text = converter.convert("".join(paragraphs))
    pieces = [s.strip() for s in re.split(r"[，。！？；、,!?;\n]+", text) if s.strip()]
    if not 2 <= len(pieces) <= 16:
        return None
    if len({len(line) for line in pieces}) != 1:
        return None
    if not 4 <= len(pieces[0]) <= 8:
        return None
    if not all(CJK.fullmatch(line) for line in pieces):
        return None
    return pieces


def partition(text: str) -> str:
    """稳定哈希分割；重复诗在分割前合并，不受下载/遍历顺序影响。"""
    number = int(hashlib.sha256(("shiyun-v1:" + text).encode()).hexdigest()[:8], 16) % 1000
    return "train" if number < 900 else "valid" if number < 950 else "test"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--min-count", type=int, default=3)
    parser.add_argument("--max-vocab", type=int, default=12000)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    sources = download(output / "raw", args.workers)
    converter = OpenCC("t2s")
    unique, reasons, file_manifest = {}, Counter(), []
    for path in sources:
        raw = path.read_bytes()
        file_manifest.append({"path": str(path.relative_to(output)), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)})
        for poem in json.loads(raw):
            reasons["raw_records"] += 1
            lines = poem_lines(poem.get("paragraphs", []), converter)
            if lines is None:
                reasons["excluded_irregular_or_damaged"] += 1
                continue
            text = "\n".join(lines)
            if text in unique:
                reasons["exact_duplicates_after_normalization"] += 1
                continue
            unique[text] = {"id": hashlib.sha256(text.encode()).hexdigest()[:20],
                            "title": converter.convert(poem.get("title", "")),
                            "author": converter.convert(poem.get("author", "")),
                            "lines": lines, "source": str(path.relative_to(output / "raw")),
                            "split": partition(text)}
    records = sorted(unique.values(), key=lambda record: record["id"])
    counts = Counter(character for record in records if record["split"] == "train"
                     for line in record["lines"] for character in line)
    vocabulary = SPECIALS + [char for char, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
                            if count >= args.min_count][:args.max_vocab - len(SPECIALS)]
    char_to_id = {char: index for index, char in enumerate(vocabulary)}
    (output / "vocab.json").write_text(json.dumps(vocabulary, ensure_ascii=False), encoding="utf-8")
    stats = {"upstream": REPOSITORY, "revision": REVISION, "normalization": "OpenCC t2s",
             "filters": {"lines": [2, 16], "characters_per_line": [4, 8], "equal_line_length": True},
             "min_count": args.min_count, "vocab_size": len(vocabulary), "counts": dict(reasons), "splits": {}}
    for split in ("train", "valid", "test"):
        selected = [record for record in records if record["split"] == split]
        corpus_path = output / f"{split}.jsonl"
        with corpus_path.open("w", encoding="utf-8") as stream:
            for record in selected:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        buckets = {}
        unknown = total = 0
        for record in selected:
            lines = record["lines"]
            key = f"{len(lines)}x{len(lines[0])}"
            encoded = [[char_to_id.get(char, 2) for char in line] for line in lines]
            buckets.setdefault(key, []).append(encoded)
            unknown += sum(index == 2 for line in encoded for index in line)
            total += sum(map(len, encoded))
        # npz 是训练张量格式，不产生额外交付压缩包。
        np.savez(output / f"{split}.npz", **{key: np.asarray(value, dtype=np.int32) for key, value in buckets.items()})
        stats["splits"][split] = {"poems": len(selected), "characters": total,
                                  "unknown_characters": unknown, "unknown_rate": unknown / max(total, 1),
                                  "forms": {key: len(value) for key, value in sorted(buckets.items())},
                                  "sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest()}
    stats["vocab_sha256"] = hashlib.sha256((output / "vocab.json").read_bytes()).hexdigest()
    (output / "corpus_manifest.json").write_text(json.dumps({"statistics": stats, "files": file_manifest}, ensure_ascii=False, indent=2))
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
